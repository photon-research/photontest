# Writing RTS scripts for PhotonTest

PhotonTest runs strategy scripts written in RealTest's script language (`.rts` files). A script says
where the bars come from, which formulas to compute, which strategies to trade and which limits bind
them together. PhotonTest reads the script, computes every formula for every symbol, and simulates
the whole portfolio bar by bar.

This guide is for people and for coding agents. It covers what a script can contain, what each part
does in PhotonTest, what PhotonTest adds, and what it refuses and why. It is short on purpose. The
detailed rules, with their evidence, are in
[REALTEST_COMPATIBILITY.md](reference/REALTEST_COMPATIBILITY.md) and
[REALTEST_MEASURED_RULES.md](reference/REALTEST_MEASURED_RULES.md). The full
formula language (shared with the Python DSL) is in [DSL_REFERENCE.md](reference/DSL_REFERENCE.md).
For RealTest's own syntax and behavior, see the [RealTest documentation](https://mhptrading.com/docs/).

Two rules of thumb:

- **PhotonTest refuses what it cannot run faithfully.** It stops with a clear error instead of
  guessing. It never quietly drops a line that would change the result.
- **When this guide does not list something, check it.** Run `photontest rt-audit SCRIPT`, or the
  `check_script` tool over MCP (see [Running a script](#1-running-a-script)). If the check, the audit
  or the run refuses it, it is not supported.

**Contents**

1. [Running a script](#1-running-a-script)
2. [Script layout](#2-script-layout)
3. [Sections](#3-sections)
4. [Where the bars come from](#4-where-the-bars-come-from)
5. [Settings](#5-settings)
6. [Parameters, Data, Library and Template](#6-parameters-data-library-and-template)
7. [Formulas](#7-formulas)
8. [Strategy items](#8-strategy-items)
9. [Order types](#9-order-types)
10. [Groups of strategies](#10-groups-of-strategies)
11. [What PhotonTest adds](#11-what-photontest-adds)
12. [What PhotonTest refuses](#12-what-photontest-refuses)
13. [Example scripts](#13-example-scripts)

## 1. Running a script

| Command | MCP tool (agents) | What it does |
|---|---|---|
| `photontest -test SCRIPT` | `run_rts_script` (`mode: "test"`) | Runs the backtest (RealTest's Test). |
| `photontest -scan SCRIPT` | `run_rts_script` (`mode: "scan"`) | Runs the script's `Scan` section. |
| `photontest -optimize SCRIPT` | `run_rts_script` (`mode: "optimize"`) | Runs the parameter search over the `Parameters` lists. |
| `photontest -orders SCRIPT` | not offered | Writes tomorrow's orders as a file. It never sends an order to a broker. |
| `photontest rt-audit SCRIPT` | `audit_realtest_script` (`--profile full`) | Reads the script without running it and lists every finding: `first-class`, `translated`, `recipe-required`, `live-rejected`, `unsupported`. It exits with code 2 when anything is `unsupported`. Add `--json` for machine-readable output. |
| `photontest -check SCRIPT` | `check_script` | Checks the script without data and prints each problem as `FILE:LINE:COL: error: message`. What the Rust core cannot run yet depends on the data, so `-check` does not see it: `-test --core rust_only` stops at the first such reason before it simulates any trading, and a plain `-test` prints the reason on stderr the moment it falls back to the slower Python engine. |
| `photontest expand SCRIPT` (PhotonTest) | not offered | Prints the script with its PhotonTest shorthand (`Ensemble`, `Hold`, `Symbols`, `Filter`, `Default`, `Budget`, `Using: @Group`) written out as plain RealTest, for Test mode. See "Expanding a script" below. |

Over MCP, `--output DIR` is the `output_dir` argument, `--bind SOURCE=LOCAL` is `bindings`
(`{"SOURCE": "LOCAL"}`) and `--data` is `data`; every path must be inside the server's data roots.

`-test`, `-scan`, `-optimize` and `-orders` also take `--output DIR` (where to write requested
files), `--json` (a machine-readable summary) and `--bind SOURCE=LOCAL`. `--bind` points a file named in the
script (for example a CSV on another PC) at a file on this PC without editing the script. It may be
repeated.

From Python, `photontest.realtest_execution.run_rts(path, mode="test")` does the same as `-test`.

### Expanding a script (PhotonTest)

`photontest expand SCRIPT` prints the plain RealTest script that a run imports. It is the same lowering the run
uses (`photontest.rts_expand.expand_rts`, from `rts_import.lower_rts_script`), so the expanded script imports to
the same strategies, Data and StatsGroups and trades exactly the same. Use it to read what a short script does, or
to hand a script to RealTest.

- Strategies are printed flat: the template items merged in, an `Ensemble` block as its copies, `Hold`,
  `Symbols`, `Filter` and the Ensemble split written into the items, `Budget` multiplied into `Quantity`.
  Templates and the `Default:` line are dropped.
- Data becomes one `Data:` section with the Ensemble Data copies, in the order the run reads them (a repeated
  name sits where its last declaration was, so it keeps that declaration's `BarSize`).
- StatsGroups list their final members (`@Group` filled in, Ensemble copies in place of the block); the
  StatsGroup that holds an ensemble's copies follows the last StatsGroup; `Budget:` lines are removed.
- Everything else is the script as the run reads it: `Include` files inlined, comments removed, one blank line
  between sections. A script without shorthand comes out as just that.
- A PhotonTest engine addition, such as `Calendar:`, keeps its line with `// not RealTest: Calendar (PhotonTest
  engine feature)` above it, so `-check --realtest` still names exactly those lines.
- Test mode only: a script that reads its run mode (`?RunMode`, `#ifdef optimize` and the other mode names,
  `TestInclude`, `ScanInclude`, `OrdersInclude`) is refused. A script with `-check` errors is refused too.
- `--output FILE` writes the script instead of printing it. Paths written relative to the script stay relative
  when FILE is in the script's folder (or the script is printed) and become absolute when FILE is in another
  folder, so they name the same files. A path bound with `--bind` stays as written: run the expanded script with
  the same `--bind`.
- The named axes of `Ensemble: N, Cut` stay in `Parameters:`; the copies no longer read them.

## 2. Script layout

```rts
Notes:
    Free text. PhotonTest ignores it.

Settings:
    AccountSize: 100000
    StartDate: 2025-01-01
    EndDate: Latest
    BarSize: Hourly

Data:
    FastAvg: MA(C, 24)
    SlowAvg: MA(C, 96)

Strategy: TrendLong
    Side: Long
    EntrySetup: Cross(FastAvg, SlowAvg)
    ExitRule: FastAvg < SlowAvg
    QtyType: Percent
    Quantity: 10
    MaxPositions: 5
```

- **Sections** start with a keyword and a colon: `Settings:`. Strategies, templates and groups put
  their name after the colon: `Strategy: TrendLong`. Spaces in such a name are removed, so
  `Strategy: Trend Long` is `TrendLong`. Refer to it by the joined name.
- **Items** are `Name: value` lines inside a section. Indent them for the reader.
- **Comments** are `// to the end of the line`, `/* a block */` and `{ a block }`. Braces that
  carry an order attribute, such as `{TIF: Day}`, are kept (see [Order types](#9-order-types)).
- **Names are not case-sensitive.** `MA`, `ma` and `Ma` are the same function; `C` and `c` are the
  same field.
- **Your own item names** (in Data, Library, Parameters and so on) use letters, digits, dots and
  underscores, start with a letter or underscore, and are at most 80 characters. A built-in name
  such as `R` (the bar range) or `Close` cannot be reused. One name cannot appear in two different
  section types, for example as both a Data item and a Library item.
- **Encoding.** PhotonTest reads UTF-8 and Windows-1252 (ANSI) files. A file that starts with a
  UTF-8 byte-order mark is refused.
- **Include.** `Include: other.rts` pastes whole sections from another file before the script is
  read. Errors point at the line in the file they come from.

```rts
Strategy: Commented
    Side: Long
    { This brace block is a comment. }
    EntrySetup: C > MA(C, 50)    // a line comment
    /* A block comment
       over two lines. */
    ExitRule: BarsHeld >= 10
```

## 3. Sections

| Section | What it holds | In PhotonTest |
|---|---|---|
| `Notes` | Free text. | Ignored. |
| `Import` | Where the bars come from. See [4](#4-where-the-bars-come-from). | Local CSV files only. |
| `Settings` | Account size, test dates, bar size. See [5](#5-settings). | Each item is applied, ignored with a note, or refused. |
| `TestSettings`, `ScanSettings`, `OptimizeSettings`, `OrderSettings` | Settings for one run mode. | Used by that mode; kept but not applied in the others. |
| `Parameters` | Named numbers, or lists of numbers for an optimization. | Supported. |
| `Data` | Named formulas computed for every symbol on every bar. | Supported. |
| `Library` | Named formulas pasted where they are used. They may take arguments. | Supported. |
| `Template` | Strategy items that strategies reuse with `Using:`. | Supported. |
| `Strategy` | One trading strategy. See [8](#8-strategy-items). | Supported. |
| `StatsGroup`, `Combined` | Limits on a group of strategies, or on all of them. See [10](#10-groups-of-strategies). | Supported for position counts, same-symbol counts and exposure and investment caps. |
| `Benchmark` | A strategy kept apart from the account, for comparison. | Supported as a named section: `Benchmark: Name`. |
| `Sessions` | Named trading sessions, for example `9:30 - 16:00`. | Supported. |
| `StratData` | Formulas over each strategy's results, stored once per bar. | Supported within limits; native RealTest evidence is still pending. |
| `Scan` | A scan run by `-scan`. | Supported as an explicit workflow. |
| `Optimize` | An optimization run by `-optimize`. | Supported as an explicit workflow. |
| `Orders` | Tomorrow's orders, written by `-orders`. | A file only. Nothing is sent. |
| `Results`, `Graphs` | Custom result columns. | `-test` computes them for the `S.*` statistics that have a reporting history. On intraday data there is one row per trading session, as RealTest. |
| `Trades`, `TestScan` | Custom trade columns and test-scan output. | Kept when the script is loaded or audited; `-test` refuses them. |
| `Charts` | Chart settings. | Ignored. |
| `TestData` | Formulas for test-level data. | Ignored if no strategy uses it; refused if a strategy trades on it. |
| `DataValueFile`, `EventList` | Extra values or events from a file. | Numeric value files and daily event lists within limits; see the compatibility reference. |
| `TradeList` | Trades read from a file and played back. | Kept for review; not executed as a test. |
| `WalkForward` | RealTest's continuous walk-forward. | Refused. |

An unknown section name is refused.

## 4. Where the bars come from

A script names its bars in one of three ways.

**An `Import` section with a CSV file.** Paths are relative to the script's folder, and
`?scriptpath?` means that folder.

```rts
Import:
    DataSource: CSV
    CSVFile: bars.csv
    CSVFields: Date, Time, Symbol, Open, High, Low, Close, Volume
    BarSize: Hourly
    BarTimes: End

Settings:
    StartDate: Earliest
    EndDate: Latest
    BarSize: Hourly

Strategy: AnyBar
    Side: Long
    EntrySetup: C > O
    ExitRule: BarsHeld >= 3
```

- `DataSource: CSV` is the only data source. RealTest's own data providers (Norgate, RTD files and
  so on) are not read.
- `CSVFile` is one file. `DataPath` is a folder of CSV files, one per symbol.
- `CSVFields` maps columns by position. `Date`, `Symbol` and `Close` are required. A missing
  `Open`, `High` or `Low` uses the close; a missing `Volume` is 0.
- `BarTimes` says whether a bar's time is its `Start` or its `End` (the default).
- `CSVDateFmt: MDY` or `DMY`, `CSVDelim` (`Comma`, `Semicolon`, `Tab`) and `CSVNumFmt` (`Point`,
  `Comma`) describe the file. `IncludeList`, `ExcludeList`, `NoWeekends` and `RemoveLatest` filter it.
- Import `StartDate` and `EndDate` crop the history read from the file. Rows before the test start
  still warm up the indicators.
- `SaveAs` and `AlwaysImport` do nothing: PhotonTest reads the CSV itself at every run.
  `ImportMode` must be `Full`.

**`Settings: DataFile` naming a local `.csv` or `.parquet` file.**

```rts
Settings:
    DataFile: bars.csv
    StartDate: Earliest
    EndDate: Latest
    BarSize: Hourly

Strategy: AnyBar
    Side: Long
    EntrySetup: C > O
    ExitRule: BarsHeld >= 3
```

**No data source at all (PhotonTest).** A script with no `Import` and no `DataFile` runs on your default
data. PhotonTest takes the first of: the `--data` option (the `data` argument over MCP), the `PHOTONTEST_DEFAULT_DATA` environment
variable, the `default_data` setting. The script's own source always wins over the default. A
`CSVFile` that the script names but that is not on this PC is still an error (bind it with
`--bind`). Each run records the data it actually used. This is a PhotonTest extension: RealTest
always reads its own data file.

**Test dates.** `StartDate` and `EndDate` take a date (`2025-01-31`, `20250131`, `1/31/2025`,
`31-Jan-2025`) or `Earliest` / `Latest`. `Latest` is the last bar of a local CSV or Parquet source;
`Earliest` is its first bar.

## 5. Settings

Every Settings item is applied, ignored with a note, or refused. An unknown name is refused.

| Outcome | Items | Notes |
|---|---|---|
| Applied | `AccountSize`, `BarSize`, `StartDate`, `EndDate`, `DataFile`, `AllowSameName`, `EndOfTestExits`, `UseAvailableBars`, `DateInput` | `BarSize` is the test clock: `Daily` or an intraday size such as `Hourly`. `UseAvailableBars: True` lets an indicator start before it has its full window; omitted means False. |
| Applied with limits | `DateSym`, `NumBars` | Need a single local Daily source. |
| Applied with limits | `AccountType`, `DaysPerYear`, `CashIntPct`, `MarginIntPct`, `ShortLoanIntPct`, `ShortPrcdsIntPct`, `RiskFreeRateSym` | Account type and interest. The limits are in the compatibility reference. |
| Applied | `Funding`, `EMAPrecision`, `Calendar`, `Dividends` (PhotonTest) | PhotonTest extensions. See [11](#11-what-photontest-adds). |
| Ignored | Workflow items: `TestName`, `KeepTrades`, `DateDisplay`, `AlwaysImport`, `ReportsFolder`, `ReportContent`, the `Orders...` items, `OrderClerkFolder`, `ExchangeMap`, `HolidayList`, `SkipTestIf`, `SymChangeList`, the `ScanNo...` items | PhotonTest runs no RealTest refresh or follow-up action. |
| Output files | `SaveTradesAs`, `SaveStatsAs`, `SavePositionsAs`, `SaveTestListAs`, `SaveScanAs`, `TestOutput`, `ResultsFile`, `SaveChartsTo` | Loading or auditing a script ignores them. `-test` writes the first four (Daily data only) and `-scan` writes `SaveScanAs`. `TestOutput` may be `None`, `Trades` or `Stats`. `ResultsFile` and `SaveChartsTo` stop a run. |
| Used only by `-optimize` | `OptimizeMode`, `OptIterations`, `OptWalkForward` and the other `Opt...` items | Ignored by `-test`. |
| Refused | `Currency`, `CommCurrency`, `RandomSeed`, `RiskFreeRate`, `StatsIncludeCash` | They change results and have no settled mapping yet. For a rate series use `RiskFreeRateSym`. |
| Refused | `Ambiguity`, `QtyRound`, `Compounded`, `PriceRound` | RealTest itself rejects these in Settings. Put them in a Strategy or Template. |
| Refused | `StatsRollover`, `LogDetail`, `LogFile`, `SaveHistoryAs`, `SaveStatsInclude`, `ResultsByYear`, `OptNoStats` | Their meaning is not settled. |

```rts
Settings:
    AccountSize: 250000
    StartDate: 2025-01-01
    EndDate: Latest
    BarSize: Hourly
    UseAvailableBars: True
    TestName: Hourly trial       // ignored: PhotonTest names its own runs

Strategy: AnyBar
    Side: Long
    EntrySetup: C > O
    ExitRule: BarsHeld >= 3
```

## 6. Parameters, Data, Library and Template

**Parameters** are named numbers. Use them in any formula and in limits such as `MaxPositions`. A
parameter can list several values for `-optimize`; a normal test uses the first value, or the one
after `def`.

```rts
Parameters:
    Slots: 5
    Fast: 12, 24, 48             // -test uses 12
    Slow: from 48 to 144 step 48 def 96   // -test uses 96

Data:
    FastAvg: MA(C, Fast)
    SlowAvg: MA(C, Slow)

Strategy: TrendLong
    Side: Long
    EntrySetup: FastAvg > SlowAvg
    ExitRule: FastAvg < SlowAvg
    MaxPositions: Slots
```

**Data** items are formulas computed once for every symbol on every bar. Strategies read them by
name. A `BarSize:` line inside `Data` makes the items below it use that bar size, for example daily
items in an hourly test. Read them with `Extern(~Daily, x)` (see [7](#7-formulas)).

```rts
Data:
    DollarVolume: MA(C * V, 24)
    VolumeRank: #Rank DollarVolume
    BarSize: Daily
    DayTrend: MA(C, 20)

Strategy: Liquid
    Side: Long
    EntrySetup: VolumeRank <= 2 and C > MA(C, 48)
    ExitRule: BarsHeld >= 24
```

**Library** items are pasted into the formulas that use them. A Library item may take up to nine
arguments, `Arg1` to `Arg9`. An argument can be a number, a field or a formula. It cannot be the
length of a window such as the `20` in `MA(C, 20)`: PhotonTest refuses that by name.

```rts
Data:
    High48: Highest(H, 48)[1]

Library:
    Gap: (C - Arg1) / Arg1 * 100          // percent distance from Arg1
    Breakout: C > High48 * (1 + Arg1 / 100)

Strategy: Breakout2
    Side: Long
    EntrySetup: Breakout(2) and Gap(MA(C, 24)) < 10
    ExitRule: BarsHeld >= 24
```

**Template** holds strategy items that many strategies share. A strategy picks it up with `Using:`
and its own items override the template's. With several templates, the first one named wins.

```rts
Template: Base
    QtyType: Percent
    Quantity: 5
    MaxPositions: 4
    ExitRule: BarsHeld >= 24

Strategy: Up
    Using: Base
    Side: Long
    EntrySetup: C > Highest(H, 24)[1]

Strategy: Down
    Using: Base
    Side: Short
    EntrySetup: C < Lowest(L, 24)[1]
    ExitRule: BarsHeld >= 12    // overrides the template
```

### Short forms (PhotonTest)

These items are **PhotonTest additions**. Each is shorthand: PhotonTest turns it into the plain RealTest
items shown here when it imports the script, so a script with them trades exactly like the long form.
`photontest -check` names the ones a script uses.

- **`Default: Base`** on its own line (no items under it): every Strategy and Benchmark without `Using:`
  uses Template `Base`, as if it said `Using: Base`. One Default line per script; the template must exist.
- **`Hold: While X`** is `EntrySetup: X` plus `ExitRule: not (X)`: enter when X is true, hold while it
  stays true. **`Hold: Overnight`** is `ExitRule: 1` plus `ExitTime: NextOpen`: exit at the next open.
  Hold is turned into those items inside its own block, before the template is applied, so a strategy's
  Hold replaces its template's ExitRule. A block that has Hold and also one of the items Hold writes is an
  error. Other Hold values are an error.
- **`Symbols: QQQ 2, SPY 1`** trades only those symbols. The EntrySetup E becomes
  `InSet(Symbol, $QQQ, $SPY) and (E)` (with one symbol, `Symbol = $SPY and (E)`). Weights are optional
  (all or none). With weights the Quantity q becomes `(q) * IF(Symbol = $QQQ, 2 / 3, 1 / 3)`: each weight
  is divided by their sum (shown as written when the sum is exactly 1), the last symbol is the `IF`'s else
  branch and more symbols nest more `IF`s. Errors: no EntrySetup, weights without a Quantity, weights with
  `QtyFinal` or an `ExitQty`-style share count, a weight of 0 or less, a symbol listed twice.
- **`Filter: F`**, usually in a template, is ANDed into the EntrySetup: E becomes `(F) and (E)`. A
  strategy's own Filter replaces its template's, like any item. A strategy with a Filter needs an EntrySetup.

The order is fixed: Hold (in its block), then the template, then Symbols, then Filter. So

```rts
Template: Base
    Side: Long
    Quantity: 30
    Filter: C > 60

Strategy: Pair
    Using: Base
    Hold: While C > MA(C, 10)
    Symbols: QQQ 1, SPY 1
```

imports as

```rts
Strategy: Pair
    Side: Long
    Quantity: (30) * IF(Symbol = $QQQ, 1 / 2, 1 / 2)
    EntrySetup: (C > 60) and (InSet(Symbol, $QQQ, $SPY) and (C > MA(C, 10)))
    ExitRule: not (C > MA(C, 10))
```

### Ensembles (PhotonTest)

`Ensemble` is a **PhotonTest addition** and shorthand: one strategy block becomes one ordinary strategy per
combination of settings, so a rule can be averaged over several settings without writing near-copies. It is
lowered at import; the engine, the Rust core and live see only ordinary strategies.

Two ways to write the axes:

- **Named:** `Ensemble: N, Cut` in a Strategy names Parameters that list several values (`N: 2, 3, 4`,
  `Cut: from 10 to 20 step 5`, the syntax `-optimize` reads). The copies are `index_dip__N2_Cut10`, ... A named
  axis may be read only by the strategies that list it and the Data items they read. `def` and `{x}` on it are
  errors: an Ensemble axis is never also an `-optimize` axis.
- **Inline:** `Ensemble(10, 15, 20)` inside any strategy item, or a Data item the strategy reads. The values are
  numbers or Parameters names (a Parameters name stays a name, so `-optimize` over it still works). The same call
  text is one axis, so an `EntrySetup` and an `ExitRule` that both say `Ensemble(10, 15, 20)` move together; for two
  independent axes with the same values, use the named form. The copies are `index_dip__2_10`, ... (`7.5` stays
  `7.5`, a minus sign becomes `m`).

```rts
Parameters:
    SizeDip: 50

Data:
    ShortRsi: RSI(C, Ensemble(2, 3, 4))

Template: Base
    QtyType: Percent

Strategy: index_dip
    Using: Base
    Side: Long
    EntrySetup: C > MA(C, 200) and ShortRsi < Ensemble(10, 15, 20)
    ExitRule: ShortRsi > 70 - Ensemble(10, 15, 20)
    Quantity: SizeDip
```

is nine strategies `index_dip__2_10` ... `index_dip__4_20`, each `Quantity: (SizeDip) / 9`, reading Data
items `ShortRsi__2`, `ShortRsi__3`, `ShortRsi__4`, and a StatsGroup `index_dip` that holds them.

- **Order and names.** Named axes in `Ensemble:` order, then inline axes in the order the block's items use them,
  left to right (a Data item counts where it is read), then items inherited from templates. Copies run in that
  order, the last axis fastest. An axis with one value is no axis: it gets no name part and no division, and a
  block whose axes all have one value is the plain strategy (same name, no StatsGroup). So setting a named axis's
  Parameters to one value (for example with `variant_source(params={"N": 3})`) runs one member.
- **Size.** `Quantity` is the size when every copy is on: each copy gets `(q) / count`, after its templates are
  merged and after `Symbols` weights. `MaxPositions` and the other limits stay per copy. A StatsGroup `Budget`
  then scales the divided size: `((q) / 9) * (50 / 100)`. Layered blocks follow from this: with
  `MomRank <= Ensemble(1, 2, 3)` and `Quantity: SizeTrend / 2`, rank 1 is held by three copies (SizeTrend/2),
  rank 2 by two (SizeTrend/3) and rank 3 by one (SizeTrend/6), together SizeTrend. A copy with `StartPercent`,
  `Allocation`, `QtyFinal`, an `ExitQty`-style share count or no `Quantity` is an error, as with Budget.
- **Data.** A Data item that uses an axis, directly or through another Data item, becomes one copy per value of
  its own axes (`Pick__5`), at its own place among the Data items, so its `BarSize` scope is kept. Copies are
  shared: every strategy that reads it reads the matching copy, and a strategy that reads it without the axis in
  its own items becomes an ensemble over that axis. A Library item, Benchmark, StatsGroup formula or Settings item
  may not read such an item.
- **Groups.** A StatsGroup that lists the block (or `@block`) lists its copies instead, and a StatsGroup named
  after the block holds the copies with no limits, so `Extern(@index_dip, S.DDPct)` reads the ensemble as one
  sleeve. A StatsGroup of your own with the block's name is an error.
- **Errors** point at the authored line, and an error inside one copy names the copy's values, for example
  `(copy index_dip__N3_Cut20: N=3, Cut=20)`. `photontest -check` prints one line per ensemble:
  `index_dip -> 9 copies: N 2,3,4 x Cut 10,15,20 (Quantity / 9; Data ShortRsi -> 3 copies)`. More than 50
  copies in one block, a copy name already in use, an Ensemble in a Template, Library item, Parameters value,
  StatsGroup, Settings or Benchmark, and a value listed twice are errors.
- **Tools.** Alone runs, `variant_source(keep=..., drop=...)` and `OptByStrategy` work on blocks (a copy name is
  not a unit). A sweep may change a number inside `Ensemble(...)` (the copies and their names change like a hand
  edit), but not one of several identical inline calls: name that axis with an `Ensemble:` line instead.
- **Live.** Each copy is its own owner (the strategy name is the owner key). Market entries net by symbol;
  resting entries are merged only with identical same-side orders; exits stay per owner. So an ensemble can send
  more live orders than one strategy. Changing an axis's values renames copies: removed copies that hold
  positions or orders are normally run off with their old rules (entries off, exits on), but a dependency
  conflict or missing history can send them to the close path. No extra live check is added.

### Offsets (PhotonTest)

`Offsets:` is a **PhotonTest addition**: one book traded as independent sub-portfolios whose
bars close at other minutes, each with its own Parameters values and weight, combined into one portfolio.
`mNN` means bars that close NN minutes before the round hour (`Settings BarSize: Hourly`, m00 to m55) or the round
UTC day (`BarSize: Daily`, m00 to m1435). It is a multiple of 5 minutes: an offset names a phase inside its own bar,
so its range is that bar's own length. The script's Import must be 5- or 10-minute bars
(`BarSize: 5m` or `10m`, with a `Time` column); they are loaded and folded into each offset's bars, stamped at
their real close. Each offset (and the Compare run) still reads the script's data file again as an ordinary run,
but trades only the folded bars. An offset that splits a fine bar (m05 on 10-minute bars) is an error.

```text
Settings:
    BarSize: Hourly

Parameters:
    Slip: 0.0

Offsets:
    Rebalance: Continuous     // default; None: separate accounts that never rebalance
    Compare: m00              // default; None: no Compare run
    m50: Slip = -0.004, Weight = 0.4
    m20: Slip = 0.002, Weight = 0.6
```

- **An offset line** is `mNN:` followed by `Parameter = number` pairs and an optional `Weight`. Only Parameters
  names can change (not an Ensemble axis). Weights go on every offset or on none (equal); they add up to 1.
  A repeated offset, an unknown name or a value that is not a number is an error.
- **Each offset is a whole run of its own** with account `AccountSize × Weight`; nothing is shared between offsets.
  `photontest -test SCRIPT --offset m20` runs that offset alone, exactly as it runs inside the set. An offset the
  section does not name (or a script without `Offsets:`) runs the script as written with the whole account.
- **The portfolio** is the offsets' equity on the real UTC clock, from the latest first close to the earliest last
  close. `Continuous` restores the weights at every UTC midnight; `None` adds up separate accounts. Its statistics
  use day-end samples (Sharpe on 365 days). Its trades are the offsets' own trades, at each offset's account, with
  an `offset` column; under `Continuous` they do not add up to the portfolio curve.
- **Compare** runs the script as written (no offset values, whole account) on its offset's bars, beside the
  portfolio and never in it.
- **Files.** `-test --output DIR` writes the portfolio's `summary.csv` (the portfolio, each offset and the Compare
  run), `trades.csv` and `equity.csv`, and `offsets/mNN/` per offset with its own `summary.csv`, `trades.csv` and
  `equity.csv`. `--json` adds `offset_set`: each offset's numbers, the Compare run's, the portfolio against
  it and the correlation of the offsets' daily returns.
- **Not yet (refused):** DataValueFile, `Calendar`, named `Sessions`, a second clock (`BarSize` or `Session` inside
  Data or a strategy, a `Parent:` child or other secondary data, `Extern(~Daily, ...)`), `Save*As` exports, the trial
  log and holdout options, and every mode but Test. These refusals come when the set runs: `photontest -check` does
  not make them. From
  Python, `photontest.offset_set.run_offset_set` runs the same sets on any fine bars.

### Columns (PhotonTest)

`Column(...)` is a **PhotonTest addition**: a Data item whose values come from your own Python function. The
function is computed once, before the bar loop, and formulas read the item's name like any other column.

```rts
Parameters:
    Lookback: 60

Data:
    MomZ: Column("lab.features:momentum_z", lookback = Lookback)
    Strong: MomZ > 1 and C > MA(C, 50)

Strategy: Leaders
    Side: Long
    EntrySetup: Strong
    ExitRule: MomZ < 0
    SetupScore: MomZ
```

- **The item.** `Column(...)` must be the whole Data item. The first value, in quotes, is `module:function`. The
  other keywords go to the function as numbers, quoted text, `True` or `False`, lists, or Parameters names, so
  `-optimize` can vary them. `out = "name"` picks one output of a function with several, and
  `causal_check = "off"` turns the look-ahead checks off. Inside `Column(...)`, `=` sets a keyword.
- **Trust.** The function must carry the `@pt.column` marker, and its module must be offered by an installed
  package (the `photontest.columns` entry point) or listed in `PHOTONTEST_TRUSTED_COLUMN_MODULES`.
  `photontest -check`, `photontest expand` and agent validation never import it: a mistake in the function shows
  up only when the test runs.
- **Dates.** The column runs on the test bar size and sees bars only up to the test end date. Its first `warmup`
  bars per symbol are missing, and it never moves the test start. Before each run, PhotonTest checks that the
  column does not look ahead.
- **Not in this release.** Live and paper trading, `-scan`, a `Column` below a `BarSize` or `Session` line that
  changes the clock or with a clock word at the start of its name (`DailyMom`), a Data item that reads a column in
  a script whose Data section uses clocks, a strategy whose own `BarSize` differs from the test's that reads one,
  and `Column(` anywhere but a whole Data item. Each is refused with a message that names the item.

How to write the function, trust it and read every message: [the columns guide](guides/COLUMNS_AND_LEARN.md).

### Learn (PhotonTest)

`Learn(...)` is a **PhotonTest addition**: a Data item whose values are the forecasts of a model trained on the
script's own formulas. The model is trained step by step through time, before the bar loop, and formulas read the
item's name like any other column.

```rts
Parameters:
    Win: 500

Data:
    IBS: (C - L) / (H - L)
    Pred: Learn(target = FwdRet(24), features = [IBS, RSI(C, 14), ROC(C, 24)], model = ridge, window = Win)
    Risk: Learn(target = FwdVol(24), features = [ATR(24) / C, StdDev(ROC(C, 1), 24)], model = ridge, window = Win)

Strategy: Forecast
    Side: Long
    EntrySetup: Pred > 0
    ExitRule: Pred < 0
    SetupScore: Pred
    QtyType: Percent
    Quantity: Min(25, 0.5 / Risk)
```

- **The item.** `Learn(...)` must be the whole Data item. It takes `target = ...` and `features = [...]`, and
  optionally `rows`, `model`, `budget`, `retrain`, `window`, `pool`, `seed`, `weights`, `recency` and `monotone`. Inside `Learn(...)`,
  `=` sets a keyword; inside the target, the features and `rows`, the normal formula rules apply.
- **Targets.** `FwdRet(n)` is the return from the next open to the open `n` bars later, `FwdRet(n, Close)` from
  this close to the close `n` bars later, `FwdVol(n)` the volatility of the next `n` close-to-close log returns,
  and `#PercentRank FwdRet(n)` the rank of `FwdRet(n)` among the symbols (0 to 100). A yes/no target compares
  `FwdRet` with a number or a Parameters name, joined by `and`, `or` and `not`, and its forecast is a probability.
  `Barrier(up, down, bars)` is yes/no too: 1 when a High reaches `O[t+1] * (1 + up)` before a Low reaches
  `O[t+1] * (1 - down)` within `bars` bars (a bar that touches both is decided by the engine's same-bar rule),
  known at the close of bar `t+bars`. `Barrier(up, down, bars, side = short)` is the short sale: 1 when a Low reaches `O[t+1] * (1 - up)`
  before a High reaches `O[t+1] * (1 + down)`. `up` and `down` may be formulas read on the signal bar, such as
  `Barrier(2 * ATR(14) / C, ATR(14) / C, 10)`; they follow the feature rules, and a row whose level is missing or
  out of range has no label. `FwdRet`, `FwdVol` and `Barrier` read later bars, so they are allowed only as a `Learn`
  target; anywhere else they are an error.
- **Training.** Each refit (Monthly on daily bars and Weekly on intraday bars by default, or every N bars) trains
  only on rows whose outcome is known at its close, inside a rolling window of bars, and forecasts the bars up to
  the next refit. `rows = <condition>` trains and forecasts only where the condition holds, `weights = unique`
  also weighs each row by how little its label overlaps others of its symbol (average uniqueness), `recency = <bars>`
  halves a row's weight for every that many bars of age, and `monotone = [1, 0, -1]` lets the forecast move only
  one way with a feature (`trees`, `xgboost`, `catboost`). Features, fits and forecasts stop at the test end date, and a `Learn` never moves the test
  start.
- **Models.** `trees` (the default, LightGBM from the `photontest[ml]` extra), `ridge` (return, rank and volatility
  targets) and `logistic` (yes/no targets). `ridge` and `logistic` are built in. `lasso`, `elastic_net`,
  `random_forest`, `extra_trees` and any `sk("module:Class", name = value)` come from scikit-learn (also
  `photontest[ml]`; a module outside `sklearn.` needs the trust of a column), and `xgboost` and `catboost` from
  `photontest[ml_more]`. Without the package, `-check` warns and the run stops with the fix; no other model is
  swapped in.
- **Auto search.** `budget = normal` or `budget = thorough` makes each refit pick its model and settings from a
  short fixed list, scored on the last 20% of its own training window; `fast` (the default) searches nothing.
  Without `model` it tries a ladder of models (a ladder model that is not installed is left out with a note); with
  `model` only that model's settings. The report lists each refit's pick and why. (This `budget` is a `Learn`
  keyword, unrelated to a strategy group's `Budget:`.)
- **The report.** `-test` prints each item's forecast skill on later dates next to simple baselines, and one
  `Learn(...)` line with every setting filled in. An item with `rows` or a `Barrier` target also gets a take or
  skip table: what the signals with a forecast above the neutral threshold did against the rest.
  `photontest learn compare SCRIPT` runs each strategy alone and prints one row each, so a filtered or sized
  strategy can be compared with the setup alone. `photontest -check` and `photontest expand` never train a model.
- **Not in this release.** Live and paper trading, `-scan`, `-orders`, `Offsets:`, a `Learn` below a `BarSize` or
  `Session` line that changes the clock or with a clock word at the start of its name, a feature or `rows`
  condition that reads a forward name, `UntilTrue`, another `Learn`, `Extern`, a position value or an item on
  another clock, a Data item
  that reads a `Learn` in a script whose Data section uses clocks, and `Learn(` anywhere but a whole Data item.
  Each is refused with a message that names the item.

Every target, setting, refusal and report line: [the columns and Learn guide](guides/COLUMNS_AND_LEARN.md#11-learn-a-forecast-as-a-column).

## 7. Formulas

### Values and operators

| Kind | Write | Notes |
|---|---|---|
| Numbers | `10`, `0.5`, `-3` | |
| Arithmetic | `+ - * /` and brackets | |
| Comparison | `> < >= <= = <> !=` | A single `=` compares, as in RealTest. |
| Logic | `and`, `or`, `not` | Use the words. `&`, `\|`, `&&` and `\|\|` are refused, as RealTest refuses them. |
| Earlier bars | `C[1]`, `MA(C, 20)[2]` | `[1]` is the bar before this one. |
| Condition | `IF(cond, a, b)` | |

True is 1 and false is 0.

### Bar fields

| Field | Meaning |
|---|---|
| `O`, `H`, `L`, `C`, `V` (or `Open`, `High`, `Low`, `Close`, `Volume`) | This bar's prices and volume. |
| `Range` | `H - L`. `R` is the same. |
| `TR` | True range. |
| `BarNum` | The bar's number for this symbol, from 1. |
| `BarDate`, `BarTime` | The bar's date as `YYYYMMDD` and its time as `HHMM` (9:00 is `900`). |
| `BarDateTime` | The time the bar ends as `YYYYMMDDHHMM`: the hourly bar 23:00-24:00 of January 1, 2024 is `202401020000`. On daily bars it is the day at `0000`. `Extern(~Daily, BarDateTime)` is the end of the last finished day (the next midnight on a 24-hour session). A plain `Data:` item (no Data block with a `BarSize` in the script) cannot read it yet: the run stops with "Unknown variable". Avoid a data column named `BarDateTime`: the Python engine computes its own value over it on hourly bars, and the Rust core hands such a run to Python. |
| `DayOfWeek`, `Month`, `Year` | Calendar parts of the bar's date. Monday is 1. |
| `EndOfWeek`, `EndOfMonth` | True on the last bar of the week or month. |
| `TradingDayOfMonth`, `TradingDaysLeftInMonth` | PhotonTest only: the session's trading day number in the month (from 1), and the scheduled trading days left after it (0 on the month's last session). On daily data `C / C[TradingDayOfMonth] - 1` is the month-to-date return. |

### Functions

These run in PhotonTest (each was checked on hourly data). The full list, with every argument form,
is in [DSL_REFERENCE.md](reference/DSL_REFERENCE.md#imported-rts-numeric-functions). When a function
is not listed and you are not sure, run the script: an unknown function stops the run with
`Unknown function`.

| Group | Functions |
|---|---|
| Averages | `MA`, `EMA`, `WMA`, `DEMA`, `HMA`, `Avg(x, n)` |
| Change and momentum | `ROC`, `PctChg`, `RSI`, `MACD(12, 26)`, `Stoc(14, 3)`, `ADX`, `CCI` |
| Range and volatility | `ATR`, `StdDev`, `HVol(n, periods_per_year)` |
| Highs and lows | `Highest`, `Lowest`, `HHV`, `LLV`, `Peak`, `Trough` |
| Windows | `Sum`, `Median`, `Product`, `Rank`, `PercentRank`, `Slope`, `LinReg`, `Correl` |
| Counting | `Cross(a, b)`, `CountTrue(cond, n)`, `TrueInRow(cond, n)`, `SumSince(cond, x)`, `WhenTrue(cond, x)` |
| Math | `Abs`, `Max`, `Min`, `Round`, `Sqr` (square root, as in RealTest), `Sqrt`, `Log`, `Exp`, `Sign` |
| Choice | `IF`, `Select`, `Switch`, `InSet`, `NoNan`, `IsNan`, `Rescale` |

Window lengths must be fixed numbers or parameters. A length that changes from bar to bar is
refused.

```rts
Data:
    Trend: MA(C, 96)
    Strength: RSI(C, 14)
    Swing: ATR(24)
    Streak: TrueInRow(C > O, 6)

Strategy: Pullback
    Side: Long
    EntrySetup: C > Trend and Strength < 35 and Streak = 0
    SetupScore: ROC(C, 24)
    ExitRule: Strength > 60 or BarsHeld >= 48
```

### Across symbols

A `#` function compares all symbols on the same bar.

| Function | Meaning |
|---|---|
| `#Rank x` | Rank of x across symbols; 1 is the highest. Tied symbols share their average rank. |
| `#PercentRank x` | Rank as 0 to 100; 100 is the highest. |
| `#DenseRank x` | Rank without gaps; 1 is the highest. |
| `#Avg x`, `#Sum x`, `#Count x`, `#Median x` | Average, total, count and median across symbols. `#Count x` counts the symbols where x has a value, true or false, as RealTest does; `#Sum cond` counts where cond is true. |

`#OnePerDate` (except around `Extern($SYM, x)`) and `#SlowCalc` are refused. `#ByGroup`, `#BySect`,
`#ByIndu` and the other `#By...` tags need the matching group column in the data.

```rts
Data:
    Momentum: ROC(C, 24)
    MomRank: #Rank Momentum
    Breadth: #Avg (C > MA(C, 48))

Strategy: TopTwo
    Side: Long
    EntrySetup: MomRank <= 2 and Breadth > 0.5
    ExitRule: MomRank > 3
```

To rank only part of the universe, give the other symbols `NaN`: `#Rank IF(Cond, x, NaN)`. A symbol with `NaN`
gets no rank, and the symbols that pass `Cond` are ranked 1, 2, 3 and so on among themselves. There is no `Where`
keyword; this is the way to write it. Here only symbols above their 48-bar average are ranked.

```rts
Data:
    Uptrend: C > MA(C, 48)
    UpRank: #Rank IF(Uptrend, ROC(C, 24), NaN)

Strategy: BestUptrend
    Side: Long
    EntrySetup: UpRank = 1
    ExitRule: not Uptrend
```

A common older form uses a fake low score instead: `#Rank IF(Cond, x, -1)`. It ranks the excluded symbols after
the others. The two forms pick the same symbols while at least k symbols pass `Cond`. When fewer than k pass,
`Rank <= k` with `-1` can also pick excluded symbols, because they rank right after the others; with `NaN` it
never does. PhotonTest gives the same result on the Python, Numba and Rust cores. Native RealTest check pending:
it is not yet confirmed that RealTest also leaves a `NaN` symbol unranked.

### Extern

`Extern` reads a value from somewhere else.

| Form | Meaning |
|---|---|
| `Extern($BTCUSDT, x)` | x computed on another symbol at the same time. On a row where BTCUSDT has no bar (a hole in its data, before it lists, after its data ends) the value is `NaN`, whatever x is, as in RealTest: `Extern($BTCUSDT, BarDateTime) = BarDateTime` is true only where BTCUSDT has a bar now. A lag or window in x (`C[3]`, `Sum(V > 0, 3)`) counts BTCUSDT's own bars. |
| `Extern(~Daily, x)` | x on daily bars, read from a formula on smaller bars. It always sees the last finished day, never the day in progress. `~Weekly` works the same way, and so do RealTest's intraday sizes `~Hourly`, `~4-Hour`, `~30-Minute` (any `~N-Hour` or `~N-Minute` PhotonTest has a clock for: 1, 2, 5, 10, 15, 20, 30 minutes, 1, 4, 8 hours; another size stops with an error). The run accepts this in `EntrySetup`, `SetupScore` and `ExitRule`, and `rt-audit` gives the same answer as the run. |
| `Extern(@Name, Shares = 0)` | In `EntrySetup`: true when strategy or group `Name` does not hold this symbol. |

```rts
Data:
    MarketUp: Extern($BTCUSDT, C > MA(C, 96))

Strategy: FollowBitcoin
    Side: Long
    EntrySetup: MarketUp and C > MA(C, 48) and Extern(@FollowBitcoin2, Shares = 0)
    ExitRule: not MarketUp

Strategy: FollowBitcoin2
    Side: Long
    EntrySetup: MarketUp and C > MA(C, 24)
    ExitRule: not MarketUp
```

```rts
//
Data:
    BarSize: Daily
    DayTrend: MA(C, 20)

Strategy: DailyFiltered
    Side: Long
    EntrySetup: Extern(~Daily, C > DayTrend) and RSI(C, 6) < 25
    SetupScore: Extern(~Daily, ROC(C, 5))
    ExitRule: BarsHeld >= 24
```

### Datasets (PhotonTest)

`StoreValue(name, field)` reads one field of a catalog dataset, for example the Binance premium index
`StoreValue(premium_1h, close)`. The catalog is PhotonData's (its client's `datasets()` lists each dataset with
its fields); an unknown name or field stops the import and `-check` with the valid list. `[k]` reads earlier bars,
as on any column. This is a PhotonTest addition. Every dataset with its kind, cadence, `max_age` and fields:
[DATASETS.generated.md](reference/DATASETS.generated.md). One example script per kind: `examples/rts/datasets_*.rts`.

```text
Data:
    Premium: StoreValue(premium_1h, close)

Strategy: CheapPerp
    Side: Long
    EntrySetup: Premium < -0.001 and Premium[1] < -0.001
    ExitRule: Premium > 0
```

- **The read rule.** Each dataset row has a time it became available (`available_at`). A bar reads the
  latest row available by the bar's close, and only while it is fresh (younger than the dataset's `max_age`,
  so a missing hourly reading stays missing on its bar); otherwise the value is missing (NaN). An hourly dataset on hourly bars: the 10:00-11:00 row is first read
  at the close of the bar that ends at 11:00. On 10-minute bars, the bars that end 10:10 to 10:50 read the
  09:00-10:00 row. An event dataset (settlements) gives the sum of the events during the bar, from its start
  up to its end: an event exactly at a bar's end is read by the next bar, and an event inside a missing bar
  is read by no bar. It is 0 inside the symbol's stored coverage (PhotonData's `dataset_coverage`, without its
  missing days) and missing outside it. Nothing is read after a symbol's last bar.
- **The bars must be what they say.** The read uses each bar's start and end, so a Daily clock on bars with
  more than one bar per symbol on a day, or intraday bars whose usual spacing is not the timeframe, are
  refused. PhotonData's crypto bars are stamped with their open time. A Daily label is read as the session date, so
  Daily bars declared with `BarTimes: End` or stamped at a time of day are refused (a bar stamped at its close would
  read past it): label Daily bars by session date, or keep a shifted day's `bar_offset_minutes`.
- **Known at the close only.** A `StoreValue` column is like the bar's own `C`: a formula that runs at the
  bar's open or inside the bar cannot read it. So are a `Learn` forecast and a `Column` output, whose value on a
  bar may use that bar's close. A fill-bar quantity, an open or intrabar `Slippage`, `OpenSlip`, `LimitSlip`,
  `StopSlip` and a same-bar entry field that read any of them are refused, as for `C`, also through a `Data` item
  on its own `BarSize`; with `[1]` they run. `PriceRound` uses the step
  of the symbol's previous bar. A stop set from it at one bar can first fill on the next bar.
- **Clocks.** `StoreValue` binds on the data's own bars, which must be the test clock (Daily tests on daily
  or shifted daily bars included). `Settings BarSize: Daily` on hourly data is refused naming both sizes: the
  engine does not build a Daily test clock from hourly bars. A coarser clock reads each **completed** period at
  its decision cutoff, the end of the period's last bar: a strategy `BarSize` (Daily, 4-Hour), a Session clock,
  `DailySetup`, a Data item on another `BarSize`, `Extern(~Daily, ...)` and `Daily`, `Weekly`, `Hourly` or
  `TF(...)` with a lag of 1 or more, in strategies, Data, Library and Scan formulas.
  - An `interval` or `point` dataset gives the value bound at the symbol's last bar of the period, also when
    that value is missing: a Daily strategy on start-labelled hourly crypto bars reads the 23:00-24:00 row, never
    an earlier hour's value, and a row published after the day's close is first read the next day. A symbol
    missing the day's last bars reads its last bar that day; on an exchange early close the last bar is the
    shortened one; a period without a record is missing.
  - An `event` dataset gives the sum over the symbol's bars of the period, missing when any of them is (coverage
    unknown). An event exactly at the period's end is the next period's, and an event inside a missing bar is
    read by no period, as on the test clock.
  - A read of the forming period (`Daily(x, 0)`, or a lag that is not a whole number of at least 1) is refused,
    naming the item: a forming period has no read cutoff yet. So is a wrapper read beside a supplied timeframe
    source (a CSV Parent recipe or `tf_data`), whose bars have no StoreValue columns.
  - Wrapper periods follow the engine's grouping for O H L C (a CME Sunday open bar joins the week before; `TF`
    counts bars), strategy clocks the source clock's periods. A symbol missing a whole day reads its last own day,
    as its `C` does.
  - The Rust core runs the interval and point reads and every `Daily(x, 1+)` read. It falls back to Python for
    an event dataset on a Daily, Session or other strategy clock, and for the forms it never runs
    (`Weekly(...)`, `TF(h4, ...)`, a Data item on another clock, a data column in `DailySetup`).
- **Funding.** `Funding: StoreValue(funding, rate_x_mark)` charges a catalog event dataset as cash, for example
  the Binance funding rate times the settlement mark price. `Funding` uses the **cash cutoff**: a bar charges every
  settlement in `(bar start, bar end]`, the funding timing rule, so an 08:00 settlement is charged on the bar that
  ends at 08:00 (start- and end-labelled bars alike) and a Daily bar sums its day's settlements. A `StoreValue` in
  a strategy, Data or Library formula keeps the **signal cutoff**: the same settlement is first read on the next
  bar. The value is an amount per share, as for any `Funding` formula, so the cash is shares times rate times
  mark, not times the close; arithmetic around the call works (`StoreValue(funding, rate_x_mark) * 2`). Only a
  direct call in the `Funding` formula is read this way: a `StoreValue` reached through a Data or Library item is
  refused there, and so is a dataset that is not an `event` dataset. The run stops, naming the symbol and dates,
  when a bar the symbol could be held on lies outside the dataset's stored coverage (whole UTC days), when a
  settlement has no value (for example a missing mark record) or when a settlement falls between two of the
  symbol's bars: each would otherwise be charged as zero. Covered bars without a settlement charge 0, and nothing
  is charged before a symbol's first or after its last bar, constants in the formula included. On a missing price
  bar the formula and a `FundingFee` beside it use the last close. A CSV Parent recipe or other supplied timeframe
  source is refused with it, and a sealed holdout is cut before the dataset is read. `Funding: FundingFee` is
  unchanged.

  ```text
  Settings:
      BarSize: Hourly
      Funding: StoreValue(funding, rate_x_mark)
  ```
- Live and paper trading refuse a script that uses `StoreValue`. PhotonDesk never reuses an earlier result
  of a run that reads it: a corrected dataset row must give a new run.

`Prices: <name>` in Settings takes each bar's `O H L C` from a catalog price dataset, for example the Binance
mark price `Prices: mark_1h`. Fills, stops, marks and every formula reading `O H L C` then use those prices;
`V` and every other column (trade count, taker volumes, funding rate) stay from the trade bars. This is a
PhotonTest addition.

```text
Settings:
    BarSize: Hourly
    Prices: mark_1h
```

- **Same bars only.** The dataset must be an `interval` dataset with `open high low close`, and its cadence
  must equal the size of the bars the test trades on (an hourly dataset on hourly bars); the data's bars and the
  test clock must be the same. An hourly dataset on 10-minute or daily bars is refused at import and `-check`
  naming both sizes. Nothing is aggregated, and a supplied timeframe source (a CSV Parent recipe, `tf_data`) is
  refused, since it would trade on its own prices. An unknown name stops with the valid list.
- **Exact match.** A bar takes the record that covers exactly the bar: the record ends at the bar's end and
  starts at its start. A bar the clock shortened (an exchange session's last bar, an early close) finds none.
  The record's publication time is not used: a bar's prices are its own, like trade prices.
- **No record, no price bar.** A trade bar without such a record (or with a missing field) becomes a missing
  price bar: no order fills on it, an open position is valued at its last price, and after 5 sessions without
  a bar the position closes (`data_ended`), as for any data gap. Unlike a bar absent from the data, the market
  bar existed, so its `V`, funding rate and other columns stay: a volume formula reads its volume, and a held
  position pays or receives that bar's funding at the carried price. The run reports how many bars were made
  missing, in total and per symbol (`prices_missing` in the run's data report and PhotonDesk's run data;
  `-test` prints one `prices:` line when there are any), counting only the bars the run keeps (not a sealed
  holdout). A row that has no trade bar stays without one.
- `Prices:` and `StoreValue` work together; the prices are swapped first, so `StoreValue` reads nothing after
  a symbol's last bar on the new prices. Python: `load_flexdata(..., prices="mark_1h")`.
- Live and paper trading refuse a script that uses `Prices:`, and PhotonDesk never reuses its results.

`MinOrder: specs` in Settings refuses an order the exchange would refuse for its size: an entry or a pyramid add
whose rounded quantity is below the minimum quantity of the catalog `specs` dataset, or whose notional is below its
minimum notional, does not trade. This is a PhotonTest addition. Without the line nothing changes.

```text
Settings:
    BarSize: Hourly
    MinOrder: specs
```

- **Which minimum.** A market order uses `market_min_qty` when the symbol has one, else `min_qty`; a limit or stop
  order uses `min_qty`. Every order also needs `min_notional`: its rounded quantity times its reference price,
  which is the limit price, else the stop price, else the close of the decision bar.
- **When.** The minimum is the specs value bound at the order's decision bar, read like any `StoreValue` (known at
  that bar's close). A decision bar without the symbol's own bar (a Daily order whose day misses its last hourly
  bar) uses the symbol's last known minimum and close. A change of the minimum between the decision and the fill
  does not check the order again. The rounded quantity is the one the order would fill with, before a volume cap
  takes a slice of it; when the cash fee clip cuts the whole order, the cut quantity is checked again.
- **Exits are never blocked.** An exit, a partial exit and any other reduction trade in full even when they are
  below the minimum.
- **Refused, not resized.** The refusal reason is `below_exchange_minimum` (in the run's refused entries, beside
  the other refusal reasons, also for a refused pyramid add). A refused resting order is cancelled at once, freeing
  its slot. The rule checks the minimum only: it does not round to the exchange's lot step, so keep your own
  `QtyRound`.
- **Missing minimum.** A bar without a minimum (a symbol not in specs, or before its first snapshot) checks
  nothing there. The run warns once, naming the symbols.
- `MinOrder: specs` binds the specs fields `min_qty`, `market_min_qty` and `min_notional` like `StoreValue`
  (data identity, sweep keys). It is refused with `DynamicSizing: True` (target strategies) and with same-bar open
  entries (`use_prev_bar_for_entries=False` without an entry time) in this release, and live and paper trading
  refuse a script that uses it. `StoreValue(specs, ...)` values are exact float64 on both cores. Python:
  `options={"min_order": "specs"}` on a frame bound with
  `load_flexdata(datasets=[("specs", "min_qty"), ("specs", "market_min_qty"), ("specs", "min_notional")])`.

### Position values

| Name | Where | Meaning |
|---|---|---|
| `Shares` | Entry formulas | What this strategy holds in the symbol now. `Shares = 0` means "not already in this symbol". |
| `Shares` | `Commission`, exit quantities | The trade's or position's quantity. |
| `FillPrice` | Exits, `Commission` | The entry fill price of the position. |
| `FillPrice` | `Slippage` | The current fill's raw price (entry or exit). |
| `BarsHeld` | Exits | Bars since entry, counted on the strategy's own bars. |

Strategy statistics such as `S.Equity` are supported only in a bounded set of fields; see the
compatibility reference. On intraday bars `S.Equity` in a formula is refused (see
[12](#12-what-photontest-refuses)).

## 8. Strategy items

Every item in a Strategy or Template is mapped to PhotonTest, kept as a note, or refused. An unknown
item is refused. "Mapped" means PhotonTest runs it within the limits in the compatibility reference;
it does not mean every value RealTest accepts.

| Purpose | Items |
|---|---|
| Direction | `Side` (`Long` or `Short`) |
| Entry signal | `EntrySetup`, `SetupScore` (higher is taken first), `SetupSkip`, `EntrySkip`, `EntryScore`, `StrategyScore`, `DailySetup` |
| Entry orders | `EntryTime`, `EntryLimit`, `EntryStop`, `LimitExtra` |
| Exits | `ExitRule`, `ExitTime`, `ExitLimit`, `ExitLimitTime`, `ExitStop`, `ExitStopTime`, `ExitQty`, `ExitLimitQty`, `ExitStopQty` |
| Size | `QtyType` (`Shares`, `Value` or `Percent`; `Weight` with `DynamicSizing`), `Quantity`, `QtyFinal`, `QtyPrice`, `QtyRound`, `DynamicSizing`, `TargetNextOpen` and `TargetThisClose` (PhotonTest), `Allocation`, `StartPercent`, `Compounded`, `Reduce`, `EntryTradeValue`, `ExitTradeValue` |
| Limits | `MaxPositions`, `MaxSetups`, `MaxEntries`, `MaxPerTurn`, `MaxNewPos`, `MaxSameSym`, `MaxExposure`, `MaxGrossExp`, `MaxInvested`, `MaxLongExp`, `MaxLongInv`, `MaxShortExp`, `MaxShortInv`, `MaxNetExp`, `MinNetExp`, `MaxNetInv`, `MinNetInv`, `MaxNewExp`, `MaxNewInv`, `MaxSymExp`, `MaxCatExp`, `MaxCatInv`, `MinFreeCash`, `Category`, `MaxSameCat` |
| Costs | `Commission`, `Slippage`, `OpenSlip`, `CloseSlip`, `LimitSlip`, `StopSlip`, `FeesList`, `IgnoreDividends`, `FuturesMargin`, `RollCost`; `CashList` (dated deposits and withdrawals), `CashInOut` (a date formula's deposits, daily bars) |
| Short forms (PhotonTest) | `Hold`, `Symbols`, `Filter`, and the top-level `Default:` line; see [Short forms](#short-forms-photontest). `Ensemble`; see [Ensembles](#ensembles-photontest) |
| Other | `Using`, `BarSize` (the strategy's own bar size), `Session`, `Ambiguity`, `PriceRound`, `MarkToMarket` (False: closed-trade report equity, see PHOTONTEST_AND_REALTEST.md), `AllowMissingBar`, `AllowNoVolume`, `Tracker` |
| Kept as a note, no effect | `Notes`, `DebugEntry`, `DebugExit`, `DebugTargetStop`, `OrderExtra`, `OrderExtra1` to `OrderExtra9`, `OrderNote` |
| Refused | `GreedyScoring`, `ExitScore`, `CalendarSym`, `Collateral`, `CommCurrency`, `FeesInOut`, `HolidayList`, `MaxGrossInv`, `MaxSymInv`, `OrdersFile`, `OrdersMktAsLmtPct`, `TradeList` and the `TL...` items |

Notes on the common ones:

- `QtyType: Percent` with `Quantity: 10` means 10% of equity. `Shares` (the default) is a number of
  shares; `Value` is an amount of money.
- `TargetNextOpen:` and `TargetThisClose:` (PhotonTest extension, Rust core, backtests) give a `DynamicSizing: True`
  strategy two targets: the one it trades to at the next open (missing = hold through the open) and the one at this
  close. Give both or neither; `Quantity`, `EntryTime` and `ExitTime` are then not used. `QtyType: Weight` (also an
  extension, only with `DynamicSizing`) reads targets as fractions of equity: `0.25` is 25%, never divided by 100.
  A weights book (`docs/guides/WEIGHT_BOOKS.md`) gives both targets as columns.
- `Commission` is money per fill. A plain number is a fixed amount; a formula can use `Shares` and
  `FillPrice`, for example `0.0005 * Shares * FillPrice` for 0.05% of the traded value.
- `Slippage` is in price points: money per share or contract, a number or a formula.
- Leaving out `MaxPositions` means no limit on the number of positions.
- A strategy with its own `BarSize` decides on that bar size, for example a daily strategy in an
  hourly test. `BarsHeld` then counts that strategy's bars.

```rts
Strategy: Sized
    Side: Long
    EntrySetup: C > MA(C, 48) and Shares = 0
    SetupScore: ROC(C, 24)
    ExitRule: C < MA(C, 48)
    QtyType: Percent
    Quantity: 10
    MaxPositions: 5
    MaxSameSym: 1
    Commission: 0.0005 * Shares * FillPrice
    Slippage: 0.01
```

## 9. Order types

| What you want | Items | When it fills |
|---|---|---|
| Market entry | `EntrySetup` alone | `EntryTime: NextOpen` (the default): next bar's open. `ThisClose`: this bar's close. `NextClose`: next bar's close. |
| Limit entry (buy a dip) | `EntryLimit: price` | During the next bar, at the limit or better. |
| Stop entry (buy a breakout) | `EntryStop: price` | During the next bar, once the price reaches the stop. |
| Stop-limit entry | `EntryStop` and `EntryLimit` together | The stop triggers it; it then fills only within the limit. |
| Rule exit | `ExitRule: condition` | `ExitTime: NextOpen` (the default), `ThisClose` or `NextClose`. |
| Profit target | `ExitLimit: price` | For a long, at this price or higher. For a short, at this price or lower. |
| Stop loss | `ExitStop: price` | For a long, at this price or lower. For a short, at this price or higher. |
| Time stop | `ExitRule: BarsHeld >= n` | After n bars. |

- A price order is placed at a bar's close and works during the next bar (`EntryTime: Intraday`
  is the default for price entries). If the price is not reached, the order is dropped.
- `ExitLimitTime` and `ExitStopTime` set when a target or stop is checked: `Intraday` (the
  default), `ThisClose`, `NextOpen` or `NextClose`.
- A price that is `NaN` (not available) places no order. It is not a market order.
- A price of exactly 0 is no price.
- `{TIF: Day}` after a price keeps the order working for the rest of the session. The default is
  one bar (`{TIF: Bar}`).
- `DaysHeld` is refused: RealTest itself does not accept it. Use `BarsHeld`.

```rts
Strategy: DipBuyer
    Side: Long
    EntrySetup: C > MA(C, 96)
    EntryLimit: C - ATR(24)           // one average range below the close
    ExitLimit: FillPrice * 1.03       // profit target +3%
    ExitStop: FillPrice * 0.98        // stop loss -2%
    ExitRule: BarsHeld >= 48          // time stop
    ExitTime: ThisClose
    QtyType: Percent
    Quantity: 10
    MaxPositions: 3

Strategy: Breakout
    Side: Long
    EntrySetup: C > MA(C, 96)
    EntryStop: Highest(H, 24)
    ExitStop: Lowest(L, 12)
    ExitRule: BarsHeld >= 72
```

## 10. Groups of strategies

`StatsGroup: Name` lists strategies with `Using:` and puts shared limits on them. `Combined:` puts
limits on all strategies together. Supported limits include `MaxPositions`, `MaxSameSym` and the
exposure and investment caps (`MaxExposure`, `MaxInvested`, `MaxLongExp`, `MaxShortExp` and so on).
A limit PhotonTest does not support is refused by name.

`Benchmark: Name` defines a strategy that runs apart from the account, for comparison.

```rts
Strategy: LongSide
    Side: Long
    EntrySetup: C > Highest(H, 24)[1]
    ExitRule: BarsHeld >= 24

Strategy: ShortSide
    Side: Short
    EntrySetup: C < Lowest(L, 24)[1]
    ExitRule: BarsHeld >= 24

StatsGroup: Both
    Using: LongSide, ShortSide
    MaxPositions: 4
    MaxSameSym: 1

Combined:
    MaxPositions: 6
```

## 11. What PhotonTest adds

Each of these is a **PhotonTest addition**: RealTest does not have it. `photontest -check` names the
additions a script uses on one line, and `photontest -check --realtest` reports each one as an error.
That flag finds the known additions only; it does not prove that native RealTest runs the script. The
table is generated from the registry `photontest/rts_additions.py`.

<!-- generated:rts-additions -->
| Addition | Kind | RealTest form | What it does |
|---|---|---|---|
| Default data | behaviour | None: needs the PhotonTest engine | A script with no `Import` and no `DataFile` runs on your default data: `--data`, else the `PHOTONTEST_DEFAULT_DATA` environment variable, else the `default_data` setting. See [more](RTS_LANGUAGE.md#4-where-the-bars-come-from). |
| Funding | setting | None: needs the PhotonTest engine | Perpetual-futures funding. `Funding: FundingFee` charges the funding rate column of the data on the value of each open position at each funding time. `Funding: <formula>` sets the amount per share, for example `FundingFee * 2` to test higher funding. `Funding: StoreValue(funding, rate_x_mark)` charges a catalog event dataset (rate times settlement mark) on the bar each settlement ends in, and stops when a settlement is unknown. Available rates are charged by default unless a Commission formula already uses a funding item. `Funding: 0` turns automatic funding off. See [more](PHOTONTEST_AND_REALTEST.md#2-only-in-photontest). |
| EMAPrecision | setting | None: needs the PhotonTest engine | The EMA precision, in percent, that sets how many bars an inline `EMA`, `ATR`, `RSI` or `ADX` reads: w = round(ln(p/100 × L/2) / ln(1 − 2/(L+1))), with L = n for EMA, 2n for ATR and RSI, 3n for ADX. RealTest fixes p at 0.005, which is the default. `EMAPrecision: 0` reads the whole history. Engine option `rt_ema_precision_pct`. See [more](PHOTONTEST_AND_REALTEST.md#2-only-in-photontest). |
| Calendar | setting | None: needs the PhotonTest engine | The exchange calendar, for example `Calendar: NYSE`. Period ends such as `EndOfWeek` then see holidays: with Good Friday off, Thursday ends the week. Engine option `calendar`; giving the option a different value is an error. Without the line, period ends follow Monday to Friday. See [more](PHOTONTEST_AND_REALTEST.md#2-only-in-photontest). |
| Dividends | setting | None: needs the PhotonTest engine | `Dividends: True` pays the data's dividend column (cash per share) on each ex-date: a long receives shares times the dividend and a short pays it. Engine option `corporate_action_policy`. See [more](PHOTONTEST_AND_REALTEST.md#2-only-in-photontest). |
| ShrinkToFit | setting | None: needs the PhotonTest engine | `ShrinkToFit: 25`: an entry that would break a `Combined` exposure cap (`MaxSymExp`, `MaxExposure`, `MaxNetExp`, `MinNetExp`) is cut to the room left under it instead of dropped. The room counts the positions and every working order. The order never gets bigger than its `Quantity`, and it is still dropped when the room is below the given percent of it. Without the line an order that does not fit is dropped whole, as in RealTest. RealTest's `Reduce:` is not the same: it can make an order bigger. Rust core only. See [more](PHOTONTEST_AND_REALTEST.md#2-only-in-photontest). |
| Budget | statsgroup field | Shorthand: imported as plain RealTest text | `Budget: 40` on a StatsGroup scales each member's sizing rule to 40 percent: its `Quantity` becomes `(q) * (40 / 100)` at import. It reserves no capital; caps and statistics stay book-relative. See [more](PHOTONTEST_AND_REALTEST.md#2-only-in-photontest). |
| MaxFillExp | statsgroup field | None: needs the PhotonTest engine | `MaxFillExp: 12.5` on a StatsGroup (or `Combined`) caps the members' open positions plus each new fill at 12.5 percent of equity, checked when an entry fills, not when its order is placed: resting orders never count, and fills in one bar see each other. A fill that does not fit is refused (`max_fill_exposure`). Held positions count at the decision close, this bar's fills at their fill price. RealTest checks every cap when the order is placed. Rust core only; live and paper trading refuse it. See [more](PHOTONTEST_AND_REALTEST.md#2-only-in-photontest). |
| FillShrink | statsgroup field | None: needs the PhotonTest engine | `FillShrink: 50` beside `MaxFillExp`: a fill that does not fit is cut to the room left instead of refused, never above its order, and still refused when less than 50 percent of it fits. Rust core only. See [more](PHOTONTEST_AND_REALTEST.md#2-only-in-photontest). |
| Using: @Group | statsgroup field | Shorthand: imported as plain RealTest text | `Using: @Dips, Trend` in a StatsGroup lists the members of StatsGroup `Dips` plus `Trend`. The names are filled in at import; only members are copied, not caps or Budget. See [more](PHOTONTEST_AND_REALTEST.md#2-only-in-photontest). |
| Default template | top section | Shorthand: imported as plain RealTest text | `Default: Base` on its own line: every Strategy and Benchmark without `Using:` uses Template `Base`. Lowered at import to `Using: Base`. See [more](RTS_LANGUAGE.md#short-forms-photontest). |
| Offsets | top section | None: needs the PhotonTest engine | Offset portfolios: the book runs once per `mNN` line on bars that close NN minutes before the round hour or day (built from the Import's 5- or 10-minute bars), each with its own Parameters values and `Weight`, and the offsets are combined on the real clock (`Rebalance: Continuous` or `None`) beside a `Compare` run. `photontest -test SCRIPT --offset m20` runs one offset alone. See [more](RTS_LANGUAGE.md#offsets-photontest). |
| Hold | strategy field | Shorthand: imported as plain RealTest text | `Hold: While X` is `EntrySetup: X` plus `ExitRule: not (X)`: hold while X is true. `Hold: Overnight` is `ExitRule: 1` plus `ExitTime: NextOpen`. Lowered on the block's own items, before its template. See [more](RTS_LANGUAGE.md#short-forms-photontest). |
| Symbols | strategy field | Shorthand: imported as plain RealTest text | `Symbols: QQQ 2, SPY 1` trades only those symbols: the EntrySetup becomes `InSet(Symbol, $QQQ, $SPY) and (E)`, and weights split the Quantity: `(q) * IF(Symbol = $QQQ, 2 / 3, 1 / 3)`. Weights are optional. See [more](RTS_LANGUAGE.md#short-forms-photontest). |
| Ensemble | strategy field | Shorthand: imported as plain RealTest text | `Ensemble: N, Cut` makes one strategy per combination of the listed Parameters' values (`index_dip__N2_Cut10`, ...), each with its `Quantity` divided by the number of copies; a StatsGroup named after the block holds the copies. Data items that read an axis get one copy per value. See [more](RTS_LANGUAGE.md#ensembles-photontest). |
| Ensemble() | function | Shorthand: imported as plain RealTest text | `Ensemble(10, 15, 20)` inside a strategy item or a Data item it reads: one copy per value, as with `Ensemble:`, without a Parameters line. The same call text is one axis. See [more](RTS_LANGUAGE.md#ensembles-photontest). |
| Filter | strategy field | Shorthand: imported as plain RealTest text | `Filter: F`, usually in a template, is ANDed into each strategy's EntrySetup: `(F) and (E)`. A strategy's own Filter replaces the template's. See [more](RTS_LANGUAGE.md#short-forms-photontest). |
| Formula caps | statsgroup field | None: needs the PhotonTest engine | A StatsGroup's `MaxPositions`, `MaxExposure`, `MaxNetExp` or `MinNetExp` may be a formula, evaluated once per bar on the book at the decision close. RealTest caps are numbers only. See [more](PHOTONTEST_AND_REALTEST.md#2-only-in-photontest). |
| Tracker: True | strategy field | None: needs the PhotonTest engine | Runs the strategy as a standalone tracker. RealTest uses `Visible` or `Hidden` to add a tracker; PhotonTest accepts those too. See [more](PHOTONTEST_AND_REALTEST.md#2-only-in-photontest). |
| EntrySkipEachBar | strategy field | None: needs the PhotonTest engine | `EntrySkipEachBar: True`: a daily strategy's resting entry checks `EntrySkip` on every intraday bar it waits, on the previous bar's close and the intraday clock, and is cancelled when it holds. RealTest checks `EntrySkip` once, on the decision bar. See [more](PHOTONTEST_AND_REALTEST.md#2-only-in-photontest). |
| Book totals bars back | syntax | None: needs the PhotonTest engine | `Combined(PositionSum(...))[k]` (also `OrderSum` and an item built from them) is the book total at the close `k` bars back. RealTest's guide says `PositionSum(...)[offset]` has no meaningful result. See [more](PHOTONTEST_AND_REALTEST.md#2-only-in-photontest). |
| StdDev(S.NetPct, n) | function | None: needs the PhotonTest engine | The volatility of equity: the population standard deviation of the scope's `S.NetPct` over the last `n` completed bars. Kept as a PhotonTest addition until a native RealTest check settles it. See [more](PHOTONTEST_AND_REALTEST.md#2-only-in-photontest). |
| IsStopLimitFill | function | None: needs the PhotonTest engine | `IsStopLimitFill` in a Commission or Slippage formula is 1 for a stop or limit fill and 0 for a market fill, so one cost item can price both exit kinds. See [more](PHOTONTEST_AND_REALTEST.md#2-only-in-photontest). |
| StoreValue | function | None: needs the PhotonTest engine | `StoreValue(premium_1h, close)` reads a field of a catalog dataset (the PhotonData client's `datasets()`) on each bar: the latest record published by the bar's close (an event dataset: the sum of the events during the bar), known only at that close, like `C`. A coarser clock reads each completed period (an interval value at its last bar, an event sum); a forming period is refused; live and paper trading refuse it. See [more](RTS_LANGUAGE.md#datasets-photontest). |
| Column() | function | None: needs the PhotonTest engine | `MomZ: Column("lab.features:momentum_z", lookback = 60)`, as a whole Data item, makes a column from a trusted Python function marked `@pt.column` (offered by an installed package, or its module listed in `PHOTONTEST_TRUSTED_COLUMN_MODULES`). It runs before the bar loop on the test bar size, and formulas read `MomZ` like any other column. `-check` never imports the function. Backtests only. See [more](RTS_LANGUAGE.md#columns-photontest). |
| Learn() | function | None: needs the PhotonTest engine | `Pred: Learn(target = FwdRet(5), features = [IBS, RSI(C, 2)], model = ridge)`, as a whole Data item, fits a model walk-forward before the bar loop: each refit trains only on labels complete at its cutoff and forecasts the bars up to the next refit. Formulas read `Pred` like any other column. Targets: `FwdRet(n)`, `FwdRet(n, Close)`, `FwdVol(n)`, `#PercentRank FwdRet(n)`, yes/no comparisons of `FwdRet` and `Barrier(up, down, bars)`, with `side = short` for a short sale and `up` and `down` as numbers or formulas read on the signal bar (`Barrier(2 * ATR(14) / C, ATR(14) / C, 10)`); these forward names are allowed only as a Learn target. Models: `trees` (the default, LightGBM from the `photontest[ml]` extra), `ridge`, `logistic`, scikit-learn models (`lasso`, `elastic_net`, `random_forest`, `extra_trees`, `sk(...)`), `xgboost` and `catboost`. `rows`, `weights`, `recency` and `monotone` are optional knobs, and `budget = normal` or `thorough` searches models and settings in each training window. `-check` never fits. Backtests only. See [more](RTS_LANGUAGE.md#learn-photontest). |
| Prices | setting | None: needs the PhotonTest engine | `Prices: mark_1h` takes each bar's `O H L C` from a catalog price dataset (the PhotonData client's `datasets()`) whose bars have the same size as the test's; `V` and the other columns stay from the trade bars. A bar without an exact record becomes a missing bar (no fill, held at the last mark), and the run reports how many. Live and paper trading refuse it. See [more](RTS_LANGUAGE.md#datasets-photontest). |
| MinOrder | setting | None: needs the PhotonTest engine | `MinOrder: specs` refuses an entry or add whose rounded quantity is below the exchange minimum of the catalog `specs` dataset at its decision bar (`market_min_qty` for a market order when present, else `min_qty`), or whose notional at the order's limit, stop or decision close is below `min_notional`; the refusal reason is `below_exchange_minimum`. Exits are never blocked, `QtyRound` is unchanged, and live and paper trading refuse it. See [more](RTS_LANGUAGE.md#datasets-photontest). |
| Equity statistics on intraday bars | behaviour | None: needs the PhotonTest engine | `S.TWEQ`, `S.NetPct`, `S.DDPct` and the other equity statistics settle at every closed intraday bar. Not detected by `-check`. See [more](PHOTONTEST_AND_REALTEST.md#2-only-in-photontest). |

Tools that are not part of a script: `-check`, `rt-audit`, `--bind`, `Sweeps`, `Alone`, `expand`, `Script history`, `P&L breakdown`, `PhotonDesk and agents`, `Python API`, `Engine options`, `Live trading`. See [PHOTONTEST_AND_REALTEST.md](PHOTONTEST_AND_REALTEST.md#2-only-in-photontest).
<!-- /generated:rts-additions -->

```rts
//
Settings:
    BarSize: Hourly
    Funding: FundingFee

Strategy: HoldPerp
    Side: Long
    EntrySetup: C > MA(C, 96)
    ExitRule: C < MA(C, 96)
```

## 12. What PhotonTest refuses

PhotonTest refuses a script rather than run it differently from what it says. Each refusal names the
item and the reason.

| Refused | Why | Use instead |
|---|---|---|
| `&`, `\|`, `&&`, `\|\|` | RealTest rejects them. | `and`, `or` |
| `DaysHeld` | RealTest does not recognize it. | `BarsHeld` |
| `DateBars(date)` | It looks at bars after today (look-ahead). | |
| `FwdRet`, `FwdVol`, `Barrier` outside a `Learn` target | They read later bars (look-ahead). | A [`Learn(target = ...)`](#learn-photontest) item. |
| `S.Equity` or `Combined(S.Equity)` in a formula on intraday bars | RealTest reads them from later bars (look-ahead). | Size with `QtyType: Percent`. |
| `KAMA`, `AEMA`, `AESD`, `ICDF`, `Random` and `RandomSeed` | RealTest's start-up values or random numbers are not reproduced. | Compute the values elsewhere and read them as data. |
| `#OnePerDate x`, `#SlowCalc` | RealTest's results are not reproduced. | |
| A window length that changes by bar, or a Library argument used as a window length | No exact reproduction. | A fixed number or a parameter. |
| A Data item that is only `NaN` | PhotonTest cannot keep RealTest's meaning of a missing value. | |
| A strategy that trades on `TestData` | TestData is not run. | Move the formula to `Data`. |
| Unknown sections, settings or strategy items | Nothing should be dropped silently. | |
| The Settings and strategy items listed as refused in [5](#5-settings) and [8](#8-strategy-items) | No settled mapping yet. | |
| `WalkForward` | Continuous walk-forward state is not reproduced. | `-optimize` |
| Data providers other than local CSV or Parquet | PhotonTest reads only local files. | Export the bars to CSV. |

PhotonTest also keeps every run causal: a decision never uses a price or value that was not known at
that moment. Where RealTest would use a later value, PhotonTest refuses or waits for the finished bar.
The cases are listed under "Deliberate RealTest differences" in the
[compatibility reference](reference/REALTEST_COMPATIBILITY.md#deliberate-realtest-differences).

```rts
// expect-error: Boolean operator '&' is refused
Strategy: Symbols
    Side: Long
    EntrySetup: C > O & C > C[1]
    ExitRule: BarsHeld >= 5
```

```rts
// expect-error: allowed only as the target of a Learn
Data:
    Ahead: FwdRet(5) > 0

Strategy: Peek
    Side: Long
    EntrySetup: Ahead
    ExitRule: BarsHeld >= 5
```

```rts
// expect-error: DaysHeld is an unrecognized syntax element
Strategy: OldTimeStop
    Side: Long
    EntrySetup: C > O
    ExitRule: DaysHeld >= 5
```

```rts
// expect-error: rejects this strategy element in Settings
Settings:
    Ambiguity: Stop

Strategy: AnyBar
    Side: Long
    EntrySetup: C > O
    ExitRule: BarsHeld >= 3
```

```rts
// expect-error: GreedyScoring
Strategy: Greedy
    Side: Long
    EntrySetup: C > O
    ExitRule: BarsHeld >= 3
    GreedyScoring: True
```

## 13. Example scripts

Five complete scripts and a worked shorthand book are in [`examples/rts/`](../examples/rts/) of the PhotonTest source. An MCP agent
can read one with `read_script` only when that folder is inside a data root; section 2 shows a whole
script either way. Each starts with a plain-words
comment saying what it shows. They have no `Import` section, so they run on your default data
, for example hourly Binance futures bars.

| File | Shows |
|---|---|
| [`default_data_trend.rts`](../examples/rts/default_data_trend.rts) | No `Import`, `EndDate: Latest`. |
| [`perp_funding.rts`](../examples/rts/perp_funding.rts) | `Funding: FundingFee`, long and short. |
| [`daily_filter.rts`](../examples/rts/daily_filter.rts) | Daily Data items and `Extern(~Daily, x)` in `EntrySetup` and `SetupScore`. |
| [`strategy_family.rts`](../examples/rts/strategy_family.rts) | 32 strategies sharing Data, Library and Template items, with group limits. |
| [`order_types.rts`](../examples/rts/order_types.rts) | Limit and stop entries, profit target, stop loss, time stop, entry and exit timing. |
