# Writing RTS scripts for PhotonTest

PhotonTest runs strategy scripts written in RealTest's script language (`.rts` files). A script says
where the bars come from, which formulas to compute, which strategies to trade and which limits bind
them together. PhotonTest reads the script, computes every formula for every symbol, and simulates
the whole portfolio bar by bar.

This guide is for people and for coding agents. It covers what a script can contain, what each part
does in PhotonTest, what PhotonTest adds, and what it refuses and why. For a first script,
[Scripts on one page](guides/SCRIPTS_ON_ONE_PAGE.md) is enough. The
detailed rules are in [PHOTONTEST_AND_REALTEST.md](PHOTONTEST_AND_REALTEST.md). The full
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
| `photontest -optimize SCRIPT` | `run_rts_script` (`mode: "optimize"`) | Tries the values listed in `Parameters` and ranks the results. See [6](#6-parameters-data-library-and-template). |
| `photontest -orders SCRIPT` | not offered | Writes tomorrow's orders as a file. It never sends an order to a broker. See "The order sheet" below. |
| `photontest rt-audit SCRIPT` | `audit_realtest_script` (`--profile full`) | Reads the script without running it and lists every finding: `first-class`, `translated`, `recipe-required`, `live-rejected`, `unsupported`. It exits with code 2 when anything is `unsupported`. Add `--json` for machine-readable output. |
| `photontest -check SCRIPT` | `check_script` | Checks the script without data and prints each problem as `FILE:LINE:COL: error: message`. What the Rust core cannot run yet depends on the data, so `-check` does not see it: `-test --core rust_only` stops at the first such reason before it simulates any trading, and a plain `-test` prints the reason on stderr the moment it falls back to the slower Python engine. |
| `photontest -check SCRIPT --live` (PhotonTest) | not offered | Says whether live can read the script: every item that live refuses, with its line and what to write instead, or what it may buy. The start still tests it on today's prices and looks at the account. It needs no account, no keys and no prices. |
| `photontest expand SCRIPT` (PhotonTest) | not offered | Prints the script with its PhotonTest shorthand (`Ensemble`, `Hold`, `Symbols`, `Filter`, `Default`, `Budget`, `Using: @Group`) written out as plain RTS, for Test mode. See "Expanding a script" below. |

**Every evening.** `photontest evening` makes the same sheet from what you really hold, and asks what happened to the last
one: [The evening run](guides/EVENING_RUN.md). `photontest follow SCRIPT` freezes a script, and the evening run then shows how it does
on every new day.

**The order sheet.** `-orders` lists every order that is known before the next open. What a strategy decides at the
next close itself (`EntryTime` or `ExitTime: ThisClose`, `TargetThisClose`) cannot be known yet. Such a sheet starts with
`INCOMPLETE: 2 decisions need the close of 12/18/26.` and ends with a list of those strategies, their symbols and the
shares they hold. A weights book that trades at the close shows what it decided at the last close, each symbol's part of the
account and its shares, under `PROVISIONAL, no orders`: the next close decides anew. With `--json` the known orders
are in `orders`, the open decisions in `undecided_at_close` and those weights in `weights_at_last_close`. The percentage beside an entry is of `AccountSize` for a
fixed quantity, and of the account's value at the last close for a quantity that follows the account.
A stop and a target for the same shares say `Only one of these may fill`: enter them as one order that cancels the other (OCO).
The broker file links them by itself. `(Target)` beside a sale means that a `DynamicSizing` strategy's target went down.
A broker CSV file is written only when every order in it can simply be sent. Else there is the text sheet alone, and its first
lines say why: `PASSED` (that open is over), `OLD PRICES` (a symbol lacks the last session: the last completed one with Yahoo
prices or a `Calendar`, else the file's last day; one whose prices stopped more than two weeks before the newest ones has ended and does
not stop the file; when the book held it then, in the last 60 sessions, the sheet's first lines name it, as you may still hold it), `INCOMPLETE`, `ENTRY LIMIT` (more entries than a `MaxEntries`, also
one that strategies share, and the broker file has no column for it), `NO COLUMN` (the template lacks the price of a stop or the link between two sales) or `NOT KNOWN AS A US STOCK OR ETF`. `CASH` in the first lines
says that the limit and stop buys of an `AccountType: Cash` script cost more than the money left: cancel the rest when it is used. The sheet ends with the simulated account its sizes
are for, and with the net of a symbol that it both sells and buys. The sheet is for the next NYSE
session (with your own price file: of the script's `Calendar`), or the next day your `HolidayList` allows. Order sheets are for US stocks and ETFs.
Sheets run on the Rust core. If it cannot run the script, the slower Python engine writes the sheet, and one line on
stderr and the `core:` line give the reason. `--core rust_only` stops instead.

Over MCP, `--output DIR` is the `output_dir` argument, `--bind SOURCE=LOCAL` is `bindings`
(`{"SOURCE": "LOCAL"}`) and `--data` is `data`; every path, also one the script names, must be inside the server's
data roots.

`-test`, `-scan`, `-optimize` and `-orders` also take `--output DIR` (where to write requested
files), `--json` (a machine-readable summary) and `--bind SOURCE=LOCAL`. `--bind` points a file named in the
script (for example a CSV on another PC) at a file on this PC without editing the script. It may be
repeated.

`-test` prints the whole book, each strategy and each year. With `--output DIR` it also writes `report.html` (one page
to open or send: the key numbers, the account curve, its drops, years and months, each strategy, the 10 best and worst
trades), `summary.csv`, `trades.csv` and `equity.csv`. The annual return counts from the close of the first trade day. `-optimize --output DIR` writes `trials.csv`, one row per test. These files never
replace a file the run read or the script itself saves: `trades.csv` then becomes `photontest_trades.csv`.

A file the script itself names (`SaveTradesAs` and the other `Save...As` items, `OrdersFile`) is written again on every
run. If another file already has that name, one that does not start like this export, the run stops before it begins
and the file stays as it is. Move it away or choose another name.

From Python, `photontest.run_rts(path, mode="test")` does the same as `-test`.

### Expanding a script (PhotonTest)

`photontest expand SCRIPT` prints the plain RTS script that a run imports. It is the same lowering the run
uses (`photontest.rts_expand.expand_rts`, from `rts_import.lower_rts_script`), so the expanded script imports to
the same strategies, Data and StatsGroups and trades exactly the same. Use it to read what a short script does, or
to hand a script to RealTest.

- Strategies are printed flat: the template items merged in, an `Ensemble` block as its copies, `Hold`,
  `Symbols`, `Filter` and the Ensemble split written into the items, `Budget` multiplied into `Quantity` (or the two
  target fields; a `Budget` on a strategy that reads a `Node:` is refused, as plain text cannot say it).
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
- **Items** are `Name: value` lines inside a section. Indent them for the reader. A line without a name and a colon goes
  on with the item above it.
- **A line that would be lost stops the script** and is named: a first line without its colon (`Side Short`), a section
  without its colon (`Strategy Dip`), text beside a section that takes no name (`Combined: MaxPositions: 1`), a second
  `Combined:` or StatsGroup of one name, and an empty `Quantity:`, `QtyType:`, `Side:`, `MaxPositions:`, `MaxSetups:` or
  `AllowNoVolume:`, which would hide the value of a template. A line without a colon under an item of free text
  (`OrderNote`, `KeepTrades`) becomes part of that text and is not named.
- **Write an item once in a block**; of two only one could count, so the script stops. The exceptions are RealTest's: several
  `Using` lines are one list; a setting and a parameter keep their last line; Import may repeat its lists and, for more
  sources, the rest; names of your own (Data, Library, Results and so on) may be defined again with `AllowSameName: True`.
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
| `Import` | Where the bars come from. See [4](#4-where-the-bars-come-from). | Local CSV files, or free daily prices with `DataSource: Yahoo`. |
| `Settings` | Account size, test dates, bar size. See [5](#5-settings). | Each item is applied, ignored with a note, or refused. |
| `TestSettings`, `ScanSettings`, `OptimizeSettings`, `OrderSettings` | Settings for one run mode. | Used by that mode; kept but not applied in the others. |
| `Parameters` | Named numbers, or lists of numbers for an optimization. | Supported. |
| `Data` | Named formulas computed for every symbol on every bar. | Supported. |
| `Library` | Named formulas pasted where they are used. They may take arguments. | Supported. |
| `Template` | Strategy items that strategies reuse with `Using:`. | Supported. |
| `Strategy` | One trading strategy. See [8](#8-strategy-items). | Supported. |
| `StatsGroup`, `Combined` | Limits on a group of strategies, or on all of them. See [10](#10-groups-of-strategies). | Supported for position counts, same-symbol counts and exposure and investment caps. |
| `Node` | A weights tree: target weights from installed blocks. PhotonTest only. See [Nodes](#nodes-photontest). | Supported on the Rust core. |
| `Benchmark` | A strategy kept apart from the account, for comparison. | Supported as a named section: `Benchmark: Name`. |
| `Sessions` | Named trading sessions, for example `9:30 - 16:00`. | Supported. |
| `StratData` | Formulas over each strategy's results, stored once per bar. | Supported within limits. |
| `Scan` | A scan run by `-scan`. | Supported as an explicit workflow. |
| `Optimize` | An optimization run by `-optimize`. | Supported as an explicit workflow. |
| `Orders` | Tomorrow's orders, written by `-orders`. | A file only. Nothing is sent. |
| `Results`, `Graphs` | Custom result columns. | `-test` computes them for the `S.*` statistics that have a reporting history. On intraday data there is one row per trading session. |
| `Trades`, `TestScan` | Custom trade columns and test-scan output. | Kept when the script is loaded or audited; `-test` refuses them. |
| `Charts` | Chart settings. | Ignored. |
| `TestData` | Formulas for test-level data. | Ignored if no strategy uses it; refused if a strategy trades on it. |
| `DataValueFile`, `EventList` | Extra values or events from a file. | Numeric value files and daily event lists within limits; see [PHOTONTEST_AND_REALTEST.md](PHOTONTEST_AND_REALTEST.md). |
| `TradeList` | Trades read from a file and played back. | Kept for review; not executed as a test. |
| `WalkForward` | Continuous walk-forward. | Refused. |

An unknown section name is refused.

## 4. Where the bars come from

A script names its bars in one of four ways.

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

- `DataSource` is `CSV` (your own files) or `Yahoo` (see below). Other data providers (Norgate, RTD files and
  so on) are not read.
- `CSVFile` is one file. `DataPath` is a folder of CSV files, one per symbol.
- `CSVFields` maps columns by position. `Date`, `Symbol` and `Close` are required. A missing
  `Open`, `High` or `Low` uses the close; a missing `Volume` is 0.
- The `Date` column may hold the time as well (`01/06/2025 09:31`); then no `Time` column is needed.
- A run and `photontest -check` name the rows that the import leaves out: a second row for the same date and symbol (the
  first is used) and a row without a close. They also name a symbol of the `IncludeList` that the file does not have.
- `BarSize` is the size of the file's bars. Without it, the size of bars inside the day is read from their times, and the run and
  `-check` say it. When the times do not make it clear, the run asks for it.
- `BarTimes` says whether a bar's time is its `Start` or its `End` (the default).
- `CSVDateFmt: MDY` or `DMY`, `CSVDelim` (`Comma`, `Semicolon`, `Tab`) and `CSVNumFmt` (`Point`,
  `Comma`) describe the file. `IncludeList`, `ExcludeList`, `NoWeekends` and `RemoveLatest` filter it.
- Formulas can read the lists: `IncludeList: nasdaq.txt {"Nasdaq"}` names one, `InList("Nasdaq")` or `InList(1)` is 1 for its symbols, and
  `ListNum` is the number of the first list that holds the symbol. A list has no dates. With today's members of an index old results look too
  good: the stocks that were thrown out are missing.
- Import `StartDate` and `EndDate` crop the history read from the file. Rows before the test start
  still warm up the indicators.
- `SaveAs`, `AlwaysImport` and `LogFile` do nothing: PhotonTest reads the CSV itself at every run and writes no log of it.
  `ImportMode` must be `Full`.

**An `Import` section with `DataSource: Yahoo`.** Free daily prices, with no file to prepare.

```text
Import:
    DataSource: Yahoo
    IncludeList: SPY, QQQ, IWM
    StartDate: 2016-01-01
    EndDate: Latest
```

- `IncludeList` names the symbols as finance.yahoo.com writes them, or a text file with one symbol per line. It may
  repeat. A symbol Yahoo does not have stops the run.
- The first run downloads the prices and saves them. Later runs download only what is missing or older than the last
  market close. `photontest -check` never downloads.
- Prices are adjusted for splits and dividends (`Adjustment: TotalReturn`). A script made for prices without the dividend
  adjustment can get slightly different indicator values. Another `Adjustment`, or `Dividends: True` in Settings, is
  refused.
- An unfinished bar is never used, so `RemoveLatest: Partial` needs nothing. Import `StartDate`, `EndDate`,
  `ExcludeList` and `NoWeekends` work as for a CSV.
- `LongHistory: True` adds simulated history before a fund's first real price; see below.

#### Simulated history (PhotonTest)

Many funds are younger than the crash you want to see. TQQQ began in 2010. With one more line a test sees what it would have done before:

```text
Import:
    DataSource: Yahoo
    IncludeList: TQQQ, QQQ
    LongHistory: True
```

Each fund below then gets simulated daily bars before its first real one. Off unless written. The bars come from Yahoo too:

| Funds | From | Back to |
|---|---|---|
| SPY, IVV, VOO; VTI | the first S&P 500 and total market index funds (VFINX, VTSMX) | 1987; 1992 |
| QQQ, QQQM | the Nasdaq-100 index (^NDX), without its dividends | 1985 |
| IWM; IJR; IJH | the Russell 2000 with dividends (^RUTTR); a small company index fund (NAESX); MDY | 1995; 1991; 1995 |
| VTV, IWD, VUG, IWF | value and growth index funds (VIVAX, VIGRX) | 1992 |
| EFA, VEA, VXUS; VGK; EEM, VWO | foreign index funds (VGTSX, VEURX, VEIEX) | 1996; 1990; 1994 |
| VNQ, IYR | a real estate index fund (VGSIX) | 1996 |
| TLT, VGLT; IEF, IEI, VGIT; SHY, VGSH | Treasury funds, long, middle and short (VUSTX, VFITX, VFISX) | 1986; 1994; 1994 |
| AGG, BND | the first total bond market fund (VBMFX) | 1986 |
| BIL, SHV, SGOV | the 13-week Treasury bill rate (^IRX) | 1960 |
| GLD, IAU; SLV | gold and silver futures (GC=F, SI=F) | 2000 |
| IBIT, FBTC; ETHA | BTC-USD; ETH-USD | 2014; 2017 |
| 2x, 3x and inverse funds: TQQQ, QLD, PSQ, QID, SQQQ; UPRO, SPXL, SSO, SH, SDS, SPXU, SPXS; TNA, URTY, UWM, RWM, TWM, TZA; UDOW, DDM, DOG, DXD, SDOW; MVV, SAA, EFO, EET; TMF, UBT, TBF, TBT, TMV, TYD, UST; SOXL, SOXS, TECS, CURE, LABU, DRN, URE; UGL, GLL | the plain fund they multiply, and before that one began, its source above | as the plain fund |

- **How a 3x day is made:** three times the plain fund's day, less the interest on what the fund borrows (the 13-week Treasury bill rate of the day
  before plus 0.5 % a year) and its yearly fee. An inverse fund earns the bill rate on its cash.
- **How close it is:** every fund in the list was compared with the real one over all the years that both exist. A year differs by about a point
  or less on average for each time the fund multiplies. The run's notes give the average and the worst year of each fund you use. IEF is the loosest: its
  simulated moves are 0.7 times as large as the real ones.
- **What you see:** the notes name each fund, its source and its last simulated day. The report and PhotonDesk shade the time in which any fund is simulated.
  The key numbers stand beside the same numbers on real prices alone. `trades.csv` has a column `simulated`.
- **Open, high and low:** where the source has only closes (mutual funds), all four prices are that close. Old indexes have no opens; the
  close stands in. An order for the open then fills at the close of that day, one session after the signal, and rules on highs and lows see little.
  The notes say it. From 1999 on, the 2x and 3x stock funds have real opens, highs and lows behind them.
- **Volume is 0** on simulated bars, so a rule that asks for volume does not trade there.
- **Prices far back can be tiny or huge** (SQQQ in millions), as Yahoo's adjusted prices of these funds are anyway. When an order of whole shares
  buys nothing, write `QtyRound: 0` to allow parts of a share.
- **Never an order:** order sheets and live trading use real prices alone. The line may stay in the script.
- **No good free source**, so these start with their first real price: DIA, MDY, sector funds such as XLK, SMH and GDX, LQD, HYG, JNK, MUB, TIP, EMB, DBC,
  USO, GBTC, BITO, BITX, FAS, TECL, ROM, USD, ERX, EDC, AGQ, UCO, and every single stock.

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
data. PhotonTest takes the first of: the `--data` option (a file, or `yahoo:SPY,QQQ`; the `data` argument over MCP), the `PHOTONTEST_DEFAULT_DATA` environment
variable, the `default_data` setting. The script's own source always wins over the default. A
`CSVFile` that the script names but that is not on this PC is still an error (bind it with
`--bind`). Each run records the data it actually used. This is a PhotonTest extension.

**Test dates.** `StartDate` and `EndDate` take a date (`2025-01-31`, `20250131`, `1/31/2025`,
`31-Jan-2025`) or `Earliest` / `Latest`. `Latest` is the last bar of a local CSV, Parquet or Yahoo source;
`Earliest` is its first bar.

## 5. Settings

Every Settings item is applied, ignored with a note, or refused. An unknown name is refused.

| Outcome | Items | Notes |
|---|---|---|
| Applied | `AccountSize`, `BarSize`, `StartDate`, `EndDate`, `DataFile`, `AllowSameName`, `EndOfTestExits`, `UseAvailableBars`, `DateInput` | `BarSize` is the test clock: `Daily` or an intraday size such as `Hourly`. A strategy without its own `BarSize` decides on these bars, also when the Import has smaller ones; orders fill on the Import's bars. `UseAvailableBars: True` lets an indicator start before it has its full window; omitted means False. |
| Applied with limits | `DateSym`, `NumBars` | Need a single Daily source of the script's own (a file or Yahoo). |
| Applied with limits | `AccountType`, `DaysPerYear`, `CashIntPct`, `MarginIntPct`, `ShortLoanIntPct`, `ShortPrcdsIntPct`, `RiskFreeRateSym` | Account type and interest, within the limits in [PHOTONTEST_AND_REALTEST.md](PHOTONTEST_AND_REALTEST.md). |
| Applied | `Funding`, `EMAPrecision`, `Calendar`, `Dividends`, `IdleCash`, `TaxRates` (PhotonTest) | PhotonTest extensions. See [11](#11-what-photontest-adds). |
| Applied | `Currency`, `CommCurrency`, `CurrencyCost` (PhotonTest) | The money the account counts in. See [below](#an-account-in-another-currency). |
| Ignored | Workflow items: `TestName`, `KeepTrades`, `DateDisplay`, `AlwaysImport`, `ReportsFolder`, `ReportContent`, the `Orders...` items, `OrderClerkFolder`, `ExchangeMap`, `HolidayList`, `SkipTestIf`, `SymChangeList`, the `ScanNo...` items | PhotonTest runs no RealTest refresh or follow-up action. |
| Output files | `SaveTradesAs`, `SaveStatsAs`, `SavePositionsAs`, `SaveTestListAs`, `SaveScanAs`, `TestOutput`, `ResultsFile`, `SaveChartsTo` | Loading or auditing a script ignores them. `-test` writes the first four (Daily data only) and `-scan` writes `SaveScanAs`; a value that is not available reads `n/a`. `TestOutput` may be `None`, `Trades` or `Stats`. `ResultsFile` and `SaveChartsTo` stop a run. |
| Used only by `-optimize` | `OptimizeMode`, `OptIterations`, `OptWalkForward` and the other `Opt...` items | Ignored by `-test`. |
| Refused | `RandomSeed`, `RiskFreeRate`, `StatsIncludeCash` | They change results and have no settled mapping yet. For a rate series use `RiskFreeRateSym`. |
| Refused | `Ambiguity`, `QtyRound`, `Compounded`, `PriceRound` | These are strategy items, not Settings. Put them in a Strategy or Template. |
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

**Interest on idle cash (PhotonTest).** `IdleCash` pays interest on the account's cash that no position uses:

```rts
Settings:
    IdleCash: TBill          // the yield of the 13-week US Treasury bill
    // IdleCash: TBill - 0.5    what a broker may pay: half a percent a year less, never below 0
    // IdleCash: 4              a fixed 4 percent a year

Strategy: AnyBar
    Side: Long
    EntrySetup: C > O
    ExitRule: BarsHeld >= 3
```

The bill's rate comes free from Yahoo (`^IRX`) and is saved like prices, also when the script reads its prices from a
file. Interest is added before the first trade of each day, for the calendar days since the last one, at the last rate
dated before that day; the first test day earns nothing. It is part of the account's curve and has its own line in the
report, beside the Sharpe of the returns above that rate. A strategy with `Compounded: False` or a fixed size buys the
same as without the word, unless `AccountType: Cash` cuts a buy to the cash there is; one that sizes from the account
sizes from the account with its interest. The money from short sales and the margin of futures earn nothing. Futures
without `Compounded: True` earn on the starting capital less that margin. It does not go with `StartPercent`,
`CashIntPct` or `RiskFreeRateSym`. It counts in tests only: live and on order sheets nothing is added, because the
broker pays its own interest. Rust core only.

### After tax (PhotonTest)

`TaxRates` shows the results after tax beside the normal ones. It is off unless you write it, and it changes no trade, no
size and no other number.

```rts
Settings:
    TaxRates: 37, 20             // percent: gains held up to one year, longer ones. One number: 25 for all gains

Strategy: AnyBar
    Side: Long
    EntrySetup: C > O
    ExitRule: BarsHeld >= 3
```

`-test`, the report page and PhotonDesk then add the annual return and the worst fall after tax, the tax paid, an "After
tax" line in the account chart, and a table by year. `--output` also writes `after_tax.csv`.

- **Gains.** A trade, or the closed part of one, counts in the year it is sold, after its costs. Gains and losses up to
  one year are added up, then the longer ones, then one is set against the other. A short sale always counts as up to one
  year. A year's net loss goes on into the next years.
- **When.** The tax of a year leaves the account on its last trading day in the test. The real payment is later.
- **What it does to the account.** In a script that compounds, later trades would be smaller, so everything after a tax is
  scaled down in proportion. In one whose yearly return is "added up, not compounded" the trades keep their size, and only
  the tax is taken off.
- **Still held at the end.** The tax on those gains is not taken. "Still due if all were sold" names it; it is 0 when
  selling would add no tax. Trades that only the end of the test closed count here too.
- **Interest and dividends.** Interest counts as a gain up to one year. Dividends are part of a trade's gain: adjusted
  prices hold them, and `Dividends: True` adds them to the trade.
- **Left out.** The 60/40 rule for futures, wash sales, state tax, and limits on setting losses against other income.
  A script with `Offsets:` shows it per offset, not for the whole set.
  With `EndOfTestExits: False`, "still due" counts the price of the open positions alone, without their dividends and
  commission. In a script that compounds, money paid in after a tax is scaled down like the rest, so the balance after tax
  of a savings plan is too low.

`robust`, `-optimize` and walk-forward go on ranking by the normal results. Live trading ignores the line.

### An account in another currency

`Currency: EUR` makes the account count in euros. Stocks quoted in euros, dollars, pounds or yen can then stand in one account.
Without the line nothing is converted. It runs on the Rust core only; live and paper trading refuse it.

```rts
Import:
    DataSource: Yahoo
    IncludeList: SPY, SAP.DE, VOD.L
    StartDate: 2015-01-01
    EndDate: Latest

Settings:
    AccountSize: 100000          // euros
    Currency: EUR
    CommCurrency: Instrument     // the default: a commission counts in the stock's money
    CurrencyCost: 3              // changing money costs 3 basis points
    StartDate: 2015-01-01
    EndDate: Latest
    BarSize: Daily

Strategy: Dips
    Side: Long
    EntrySetup: C > MA(C, 200) and RSI(C, 2) < 10
    ExitRule: C > MA(C, 5)
    AllowMissingBar: True        // wait when the stock's market is shut the next day
    Quantity: 20
    QtyType: Percent
    MaxPositions: 5
```

- **Prices stay local.** Rules, stops, limits, `FillPrice` and `QtyType: Shares` use the stock's own money. `Percent` and `Value` sizes,
  `AccountSize`, cash, exposure limits, dividends, costs, `S.Equity`, `UnrealizedPnL`, `UnrealizedPct` and the profit are the account's.
- **`FxRatio`** is the account's money for one unit of the stock's, 1 without `Currency`. Use it where a formula mixes both:
  `Quantity: 0.01 * S.Equity / (ATR(14) * FxRatio)` with `QtyType: Shares`. It is the rate of the bar before, so no rule reads one
  that was not out yet. `S.Equity`, `Cash` and `UnrealizedPnL` in a rule count with that rate too, also at the close.
- **Limits** (`MaxExposure`, `MaxInvested`, `MaxSymExp` and the like, buying power) also count everything at the rate of the bar before, so a
  limit at the close can miss one day's move of the exchange rate, normally under 1 percent.
- **Rates:** the daily reference rates of the European Central Bank, from 1999, about 30 currencies, saved on your computer. A pair in the
  script's own data, such as `AUDUSD` or Yahoo's `AUDUSD=X`, is used first; `OptBySymbol` and PhotonDesk's benchmark always use the Bank's.
  On a holiday the last rate counts; before a currency's first rate, the first one, and the run says so. A currency without a rate is
  refused by name.
- **Which day:** fills at the close and the value at the end of a day use the rate of that day. Everything before the close uses the bar
  before: the Bank's rate is out only in the afternoon. The closes of Tokyo, Hong Kong and Sydney come before it, so there the amount of an
  order at the close uses a rate that is out some hours later. RealTest uses the day's rate for a fill at the open too.
- **Each stock's currency** comes from Yahoo, or from the `Currency` column of a `SymInfoFile`. `GBp`, `ILA` and `ZAc` are hundredths
  of pounds, shekels and rand.
- **Money is changed at the trade:** a purchase is paid in the account's money and a sale brings it back, short sales too.
  `CurrencyCost` is for that change: pence in a pound account pay nothing, nor does a future, of which only the gain is changed.
- **Several markets:** decide at the close and trade at the next open, which is right for every pair of markets. `ThisClose` in Frankfurt can
  read New York's close of the same day, hours later; the run warns. Leave out `Calendar:`, it drops the days one exchange is shut for all.
  A position ends as `data_ended` after 10 sessions without a bar (5 without `Currency`), so a week of holidays ends nothing.
- `trades.csv` gets `currency`, `entry_rate`, `exit_rate` and `fx_pnl`, the part of the profit that the exchange rate made.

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

`photontest -optimize` on this script tries every combination, `Fast` 12, 24 and 48 with `Slow` 48, 96 and 144:

- **What varies.** When a script marks parameters with `{x}`, as in `Fast: 12, 24, 48 {x}`, only those vary; the others
  stay at their default. In a script that never uses `{x}`, every parameter with several values varies. With nothing to
  vary the run stops and says so.
- **What it says.** First how many tests are about to run, for example `9 tests: Fast 3 values x Slow 3 values`. Then the
  10 best by `OptScoreCol` (`NetProfit` unless `OptimizeSettings` names another `Results` column), and the row of the
  script's own values, marked `*`. When the script sets `OptSortResults`, `OptKeepBest` or `OptKeepNoTrades`, the table
  follows them. A test without a losing trade or a fall is the best by `ProfitFactor` or `MAR`, and the smallest
  `AvgLoss` or `LossLen` is the best; the exported `SaveTestListAs` keeps RealTest's 0 and its order. `--output DIR`
  writes every test to `trials.csv`; `--json` has the same rows under `optimize`.
- **How it searches.** `OptimizeMode` is `Combinatorial` (every combination, the usual choice), `Random` (`OptIterations`
  random picks), `Sequential` (one parameter at a time) or `Defaults` (one test of the script's own values). A run has at
  most 5,000 tests.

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

These items are **PhotonTest additions**. Each is shorthand: PhotonTest turns it into the plain RTS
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
  `-optimize` can vary them. `out = "name"` picks one output of a function with several,
  `causal_check = "on"` turns the look-ahead checks on in backtests (off by default in backtests), and
  `causal_check = "off"` keeps them off explicitly. PhotonLive checks columns in live and paper trading and
  refuses an explicit `"off"` at activation. Inside `Column(...)`, `=` sets a keyword.
- **Trust.** The function must carry the `@pt.column` marker, and its module must be offered by an installed
  package (the `photontest.columns` entry point) or listed in `PHOTONTEST_TRUSTED_COLUMN_MODULES`.
  `photontest -check`, `photontest expand` and agent validation never import it: a mistake in the function shows
  up only when the test runs.
- **Dates.** The column runs on the test bar size and sees bars only up to the test end date. Its first `warmup`
  bars per symbol are missing, and it never moves the test start. With `causal_check = "on"`, PhotonTest checks
  before the run that the column does not look ahead.
- **Not in this release.** `-scan`, a `Column` below a `BarSize` or `Session` line that
  changes the clock or with a clock word at the start of its name (`DailyMom`), a Data item that reads a column in
  a script whose Data section uses clocks, a strategy whose own `BarSize` differs from the test's that reads one,
  and `Column(` anywhere but a whole Data item. Each is refused with a message that names the item.

How to write the function, trust it and read every message: [the columns guide](guides/COLUMNS_AND_LEARN.md).

### Nodes (PhotonTest)

`Node:` is a **PhotonTest addition**: a section that builds a *weights tree*, a sleeve that says how much of the
account each symbol should hold (a fraction of equity) instead of when to enter and exit. A Node combines its parts
and applies its risk overlays; a part is a *leaf* (your own column function that returns weights) or another Node,
so Nodes nest. A strategy with `Weights: Core` trades the Node `Core`'s targets at each open and each close. The
script holds no code: every block is installed. The tree is the same one `photontest.tree` builds in Python, with the
same outputs, look-ahead checks and live behaviour ([the weights guide](guides/WEIGHT_BOOKS.md) and its
[reference](reference/WEIGHT_BOOKS_REFERENCE.md)).

A Node section starts at a `Node: <name>` line in column zero whose name is letters and digits joined by single
underscores. Any other `Node:` line (indented, or with another value) is an ordinary item, so a RealTest script
with a Data, Library or Parameters item named `Node` reads as before.

```rts
Settings:
    BarSize: Daily

Node: Trend
    Slot: CloseToClose
    Parts: Leaf("sample_book:trend", lookback = 60)
    Overlays: VolTarget(target = 0.10, lookback = 20)

Node: Day
    Slot: Day
    Parts: Leaf("sample_book:day_reversal", top = 2)

Node: Night
    Slot: Overnight
    Parts: Leaf("sample_book:overnight_strength", top = 2)

Node: Core
    Parts: 0.6 * Trend, 0.3 * Day, 0.3 * Night
    EventOverlays: Hedge(symbol = "IDX", lookback = 60), IntervalCap(overnight = 1.0, day = 1.2)

Strategy: Book
    Weights: Core
```

| Field | Value |
|---|---|
| `Parts:` | A list of parts, each `weight * part` or just `part` (weight 1). A part is a Node name, `Leaf("module:function", keyword = value, ...)` or a whole script, `Script("file.rts", Name = value, ...)` (see "Scripts as parts" below). Required. |
| `Slot:` | When the Node's weights are held: `CloseToClose` (close to close), `Overnight` (close to next open), `Day` (next open to its close) or, for all Nodes of a book, `NextOpen` (decided at the close, traded at the next open). On bars finer than a day: the clock times it trades at, `Times("09:31", "every 5m 09:35-11:15", flat = "11:20")` (see "Decision times" below). Set it on a subtree; the Nodes below inherit it. |
| `Combine:` | How the parts add up: `Sum` (the default: each part times its weight) or `Priority(budget = 1, tiers = [2, 1])` (tiers share a gross budget: the parts in order, or with `tiers` the parts with the same number together, highest first) or `InverseVol(vol_lookback = 60)` (shares by one over each part's volatility; the parts' weights are their risk budgets). |
| `Overlays:` | Risk overlays on the Node's combined weights, in order: `Rebalance(when = "month_end")` (or `"week_end"`, or a number of sessions: the weights are taken at the close of the period's last session and held in between; name the exchange with `Calendar:` in `Settings`, or a holiday on that date moves it to the next session), `VolTarget(target, lookback, max_scale = 1, bars_per_year = 252)` (`bars_per_year`: the rows of the test in a year, 365 for crypto days, 52 for weeks), `DrawdownBrake(limit, floor, lookback = 252, full_history = False)`, `GrossCap(limit)`, `Scale(factor)`, `WeekdayScale(factors = {"Fri": 0.9})`, `VolRatio(short, long, short_weight = 0.5, min_scale = 0.5, max_scale = 1.5)`, `DispersionScale(symbols = ["SPY", "GLD"], period = 21, threshold = 1.5, strength = 1, window = 1250)` and `AtrGate(symbol, short = 5, long = 60, rules = [[1.2, 0.5]])`. |
| `EventOverlays:` | On the root Node only, after the slots are added up, in order: `VolTarget(target, lookback, max_scale = 1, bars_per_year = 252)` (the whole book at one volatility), `Hedge(symbol, lookback, threshold = 0, side = "both", vol_lookbacks, vol_weights)`, `IntervalCap(overnight, day, margin = {"SYM": rate}, separate = False)`, `SymbolCaps(long, short, classes = {"funds": {"symbols": ["SPY"], "long": 0.6}})`, `PairNetting(pairs = [["SPXL", "SPXS"]])`, `MinChange(absolute, relative)`, `EventWindow(input = "EarnDate", days_before = 2, days_after = 2, scale = 0.5, symbols = {"SYM": 0.25})`, `StressScale(symbol, span = 63, window = 63, center = 0.5, low = 0.75, high = 1.1)` and `DrawdownLadder(triggers = [0.1, 0.2], sizes = [0.7, 0.4], buffer = 0.02, start = "2026-12-15")`; caps after `MinChange`. |

- **Blocks.** Each block takes keywords only, as in the Python library (`docs/reference/WEIGHT_BOOKS_REFERENCE.md` section 2
  says what each does), and refuses an invalid value by name at `-check`. `Block("module:NAME", keyword = value)` in
  `Combine:`, `Overlays:` or `EventOverlays:` uses your own combiner or overlay: a `t.overlay(...)` or combiner part,
  or a function defined in that module (not one it imports, and not a class), in a module you trust under the same
  trust rule as `Column(...)`; a combiner that names a `bars` parameter gets the bars, and a combiner or node overlay that names `slot` the Node's slot. A second block of one kind on
  a Node is allowed.
- **Leaves.** A leaf is a trusted `@pt.column` function with one output that returns weights (`fn(bars, **params)
  -> DataFrame`, rows decided at each close). Its warm-up, inputs and full history come from its `@pt.column`
  marks; a warm-up function gets the leaf's defaults for keywords the script does not write. Two leaves in one Node
  cannot share a keyword name: put each in its own Node.
- **Values.** A weight or keyword is a number, quoted text, `True` or `False`, a list, a mapping with quoted keys
  (`{"SYM": rate}`, nested mappings too; RealTest's `{ ... }` comments stay comments), or a Parameters name, so `-optimize` and the source-number sweeps (`list_numbers`, `sweep_script`, PhotonDesk and
  MCP) vary Node values and weights like any other number. An Ensemble axis is refused.
- **The root.** A Node that is no part of another is a root; each root a strategy reads is one book. A root whose
  parts are all Nodes and that has no `Slot`, `Combine` (other than `Sum`) or `Overlays` of its own is the book
  itself: it adds its parts up slot by slot (the sample above). Any other root is one Node of its own book.
  **Adding `Overlays:` (or `Slot:` or `Combine:`) to such a root turns it into that one Node**: its parts are then
  combined and overlaid together, so they must share one slot (`-check` says so when they do not). To put an
  overlay over a whole slot, give it to that slot's Node; `EventOverlays:` is what acts on the whole book.
- **Reading a Node.** `Weights: Core` in a strategy trades the Node `Core`, whatever its slot. It stands for
  `DynamicSizing: True`, `QtyType: Weight`, `TargetNextOpen: Core` and `TargetThisClose: Core`; these four lines still
  work and mean the same, and `Weights` beside one of them, or beside `Quantity`, `EntryTime` or `ExitTime`, is refused.
  On a Node with `Slot: NextOpen` or decision times `Weights` is the only way to read it.
  A StatsGroup `Budget: 45` that lists the strategy trades the Node on 45 % of the account, as `weight=0.45` does in
  Python: the Node's own caps and overlays work before that factor. It needs a root Node, and strategies that read
  one Node have one Budget.
  The strategy's other fields (`Symbols`, costs, caps, `Tracker`) stay its own. A Node that is not a root gives its own weights standing alone (its overlays
  in, its parent's weight and the event overlays out): read it from a `Tracker: True` strategy to see its curve. A
  Node name is no formula name anywhere else, and it may not also name a Data, Library or Parameters item.
- **Files.** Node names are not namespaced, so a Node in an `Include` file is used by its name; a keyword inside an
  Include's `Namespace` keeps its own name.
- **Checks.** `photontest -check` names an unknown block, a block in the wrong field, a missing part, a cycle, a
  Node with two parents, `EventOverlays` below the root, children of different slots below the root, and a Node read
  without `QtyType: Weight`, each at its line. Like `Column(...)`, it never imports a leaf: an untrusted module or a
  leaf with several outputs is reported when the test runs.
- **Live and paper.** Live configs are Python: `photontest.tree.from_rts("book.rts", "Core")` gives the Node's tree
  as plain data and `pt.weights("Core", spec)` the sleeve a portfolio function returns, with no Python copy of the tree. Read the
  script once and write the spec into the book module as a constant (the daemon then never reads the `.rts` file);
  if the module reads it at run time, use `Path(__file__).with_name("book.rts")`, never a relative path
  ([the weights reference](reference/WEIGHT_BOOKS_REFERENCE.md#8-live-and-paper)).

#### Decision times

On bars finer than a day a slot is made of clock times: when the Node decides and, with `flat`, when it is out again.

```text
Import:
    CSVFile: minutes.csv
    BarSize: 1m
    BarTimes: Start
    SaveAs: minutes.rtd

Settings:
    DataFile: minutes.rtd
    BarSize: 1m
    Calendar: XNYS

Node: Opening
    Slot: Times("09:31", "every 5m 09:35-11:15", flat = "11:20")
    Parts: Leaf("my_leaves:gap"), Leaf("my_leaves:trend")

Strategy: Book
    Weights: Opening
```

- **The times** are quoted, in the exchange's time: `"09:31"`, or a window `"every 5m 09:35-11:15"` (`-close` runs to
  the last one before the close). A time reads the bars finished by then and fills at the next bar's open. Between the
  times the position is held; without `flat` it is held overnight too. Every rule, half days and missing minutes
  included, is in the [reference](reference/WEIGHT_BOOKS_REFERENCE.md#decision-times-books-on-minute-bars).
- **What the script needs.** `BarSize` finer than a day, the same in `Import` and `Settings`; `BarTimes` (which end of
  its bar a timestamp names; `End` when left out); and the exchange in `Settings`, `Calendar: XNYS` for US stocks.
- **What works with times.** `Sum`, `Priority`, `GrossCap`, `Scale`, `WeekdayScale`, `SymbolCaps` and `PairNetting`. The
  other blocks count days or read prices and are refused by name, as are daily slots and `Script(...)` parts in the same
  book. Backtests only: live and paper refuse a book with times.
- **Checks.** `photontest -check` names a time that does not read, a time in no session of the exchange (before the
  first bar is finished, or after the close), a step that does not fit the bars, a refused block, and `Overnight` or
  `Day` on bars finer than a day.

#### Scripts as parts

`Script("file.rts", Name = value, ...)` makes a whole RTS script one part of a book (a PhotonTest extension). The
script runs as a model on its own capital inside the book and adds its signed weights after each close and next
open.

```text
Node: Trend
    Slot: CloseToClose
    Parts: Leaf("sample_book:trend", lookback = 60)

Node: Swing
    Parts: Script("script_parts/ma_cross.rts", Fast = FastLen)

Node: Core
    Parts: 0.6 * Trend, 0.4 * Swing
    EventOverlays: IntervalCap(overnight = 1.0, day = 1.2)
```

- **Where it goes.** A `Script(...)` is the only part of its own Node, and that Node has no `Slot`, `Combine`,
  `Overlays` or `EventOverlays`; it takes no weight of its own (give its Node a weight in the parent). The Node is a
  root (a one-script book) or a part of a root that only adds its Node parts. Under another Node or under a root with
  `Slot`, `Combine` or `Overlays`, `-check` refuses it: put the overlay inside the script, or use `EventOverlays` at
  the root. The path is relative to the file the Node is written in.
- **How it runs.** The script runs on the book's daily bars with its own `AccountSize`, costs, allocation, calendar
  and `StartDate` (else from the first bar). Its own `Import`, `DataFile` and `EndDate` are not used; its
  `IncludeList` and `ExcludeList` choose its symbols (a symbol the book does not load is an error), but list
  membership formulas (`InList`, `ListNum`, `#ByListNum`) are refused. It reads the book data's columns its own
  `Column()` items declare as inputs and, with `Dividends: True`, the book data's dividend column. Keywords set the
  script's Parameters by name; values are numbers or the book's Parameters names, so `-optimize` and the sweeps vary
  them.
- **The weights.** After each close: the script's holdings after that close, times the close, divided by its equity.
  For the next open: its holdings after a dry run of that open priced at this close, never at the next bar, times the
  close, divided by its equity. A `DynamicSizing` (target) strategy in the script plans its next-open target at the
  decision close in that dry run, as it does in its own run. A half-invested script gives weights that sum to 0.5;
  shorts are negative. What it
  holds through both events goes to the close-to-close slot, the rest to the overnight or day slot, so
  `EventOverlays` see the true overnight and day holdings. The Node's outputs `<Node>_open` and `<Node>_close` are
  these weights (a tracker can read them).
- **Intraday orders.** Stop and limit orders and intraday exit times still run inside the script, but in a blend they
  act only at the next open or close. `-check` warns once per script part; to trade them as orders, run the script
  side by side as its own sleeve.
- **Files.** The script, its `Include` files and its list files are read when the book is read and kept in the
  book's spec, under their paths from the file the Node is written in: a live archive restarts from that copy, an
  edited script is a new version of the book, and moving the book's folder is not. A live or paper script part
  needs a `StartDate` on or after the deployment's history start (activation refuses it otherwise).
- **Weights scripts nest.** A script that is itself a weights book (`Node:` sections and one strategy that reads its
  root with `Weights`, nothing else) does not run as a model: its Nodes stand in the
  book in the part's place, named `<Node>__<its Node>` (`Swing__Trend`), and a root that only adds its Node parts
  is spread over the book's level, each part times the part's weight. Keywords set its Parameters before its Nodes
  are built, so `-optimize` varies them through the book's Parameters names. Its `StartDate` and `AccountSize` are
  not used. Refused by name: a script that embeds itself through others, and a book strategy reading the nested
  Node itself (read the root). Python: `t.script` of such a file gives its nodes for `t.book`.
- **Other scripts with Nodes run as models.** A script whose Nodes trade any other way (`EventOverlays` on its root,
  `IncludeList` or `ExcludeList`, a strategy field besides `Weights` (or the four lines it stands for) such
  as costs, caps, `MaxPerTurn` or a drift band, Settings besides the dates, `AccountSize`, `BarSize` and `DataFile`,
  `Template` or `StatsGroup` sections, other strategies beside the reading one, or the two events reading different
  Nodes) runs as a model on its own capital like any script, its Nodes inside its own run. Such a script may not hold
  `Script(...)` parts in its own Nodes (refused by name): make the nested script a part of the book instead.
- **Checks.** The book's look-ahead check is always on in live and paper trading. In a backtest the run
  option `check_columns` (`photontest -test book.rts --check-columns`) turns it on. The check reruns the
  whole part and names the script if it detects a later bar being read. The part's own column checks are off.
  The short-history test skips script parts because they read history from the start.
- **Refused by name.** An `Offsets:` section, intraday or other-timeframe bars, Nodes with
  [decision times](#decision-times) (put its Node sections in a file and `Include` that), `Learn` items,
  `DataValueFile`, `FeesList`, `CashList`, `EventList`, `Funding`, Event or symbol information data, an `Import`
  section in an `Include` file, a missing file, an unknown keyword, the script's own `-check` errors (prefixed with
  its file and line), and whatever the Rust core refuses for an event-holdings run (for example `FuturesMargin`, or
  a formula the Rust core cannot run); a script that traded but never held anything at an open or a close (its
  trades open and close inside the day).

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
  `photontest[ml]`; the class must be a scikit-learn estimator, or a class of a module of your own, which needs the
  trust of a column), and `xgboost` and `catboost` from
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
| Comparison | `> < >= <= = <> !=` | A single `=` compares. |
| Logic | `and`, `or`, `not` | Use the words. `&`, `\|`, `&&` and `\|\|` are refused. |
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
| `BarDate`, `BarTime` | The date (`YYYYMMDD`) and time (`HHMM`; 9:00 is `900`) at which the bar ends, also with `BarTimes: Start`: the hourly bar 23:00-24:00 of January 1, 2024 is `20240102` and `0`. On daily bars `BarDate` is the day. |
| `BarDateTime` | The time the bar ends as `YYYYMMDDHHMM`: the hourly bar 23:00-24:00 of January 1, 2024 is `202401020000`. On daily bars it is the day at `0000`. `Extern(~Daily, BarDateTime)` is the end of the last finished day (the next midnight on a 24-hour session). A plain `Data:` item (no Data block with a `BarSize` in the script) cannot read it yet: the run stops with "Unknown variable". Avoid a data column named `BarDateTime`: the Python engine computes its own value over it on hourly bars, and the Rust core hands such a run to Python. |
| `FxRatio` | The account's money for one unit of the symbol's, at the bar before. 1 without `Currency`. See [here](#an-account-in-another-currency). |
| `DayOfWeek`, `Month`, `Year` | Calendar parts of `BarDate`. Monday is 1. |
| `EndOfWeek`, `EndOfMonth` | True on the last bar of the week or month. Add `Calendar: NYSE` to Settings, or a period that ends on a market holiday is missed (`-check` warns). |
| `TradingDayOfMonth`, `TradingDaysLeftInMonth` | PhotonTest only: the session's trading day number in the month (from 1), and the scheduled trading days left after it (0 on the month's last session). On daily data `C / C[TradingDayOfMonth] - 1` is the month-to-date return. |

### Functions

These run in PhotonTest (each was checked on hourly data). The full list, with every argument form,
is in [DSL_REFERENCE.md](reference/DSL_REFERENCE.md#imported-rts-numeric-functions). When a function
is not listed and you are not sure, run the script: an unknown function stops the run with
`Unknown function`.

| Group | Functions |
|---|---|
| Averages | `MA` (also written `SMA`), `EMA`, `WMA`, `DEMA`, `HMA`, `Avg(x, n)` |
| Change and momentum | `ROC`, `PctChg`, `RSI`, `MACD(12, 26)`, `Stoc(14, 3)`, `ADX`, `CCI` |
| Range and volatility | `ATR`, `StdDev`, `HVol(n, periods_per_year)`, `SuperTrend(10, 3)`, `KCTop(20, 2)`, `KCBot(20, 2)` |
| Volume | `OBV(20)`, `CMF(20)`, `MFI(14)`, `ADL`, `PVT` |
| Highs and lows | `Highest`, `Lowest`, `HHV`, `LLV`, `Peak`, `Trough` |
| Windows | `Sum`, `Median`, `Product`, `Rank`, `PercentRank`, `Slope`, `LinReg`, `Correl` |
| Counting | `Cross(a, b)`, `CountTrue(cond, n)`, `TrueInRow(cond, n)`, `SumSince(cond, x)`, `WhenTrue(cond, x)` |
| Math | `Abs`, `Max`, `Min`, `Round`, `Sqr` (square root), `Sqrt`, `Log`, `Exp`, `Sign` |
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
| `#Avg x`, `#Sum x`, `#Count x`, `#Median x` | Average, total, count and median across symbols. `#Count x` counts the symbols where x has a value, true or false; `#Sum cond` counts where cond is true. |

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
never does. PhotonTest gives the same result on the Python, Numba and Rust cores.

### Extern

`Extern` reads a value from somewhere else.

| Form | Meaning |
|---|---|
| `Extern($BTCUSDT, x)` | x computed on another symbol at the same time. On a row where BTCUSDT has no bar (a hole in its data, before it lists, after its data ends) the value is `NaN`, whatever x is: `Extern($BTCUSDT, BarDateTime) = BarDateTime` is true only where BTCUSDT has a bar now. A lag or window in x (`C[3]`, `Sum(V > 0, 3)`) counts BTCUSDT's own bars. |
| `Extern(~Daily, x)` | x on daily bars, read from a formula on smaller bars. It always sees the last finished day, never the day in progress. `~Weekly` works the same way, and so do the intraday sizes `~Hourly`, `~4-Hour`, `~30-Minute` (any `~N-Hour` or `~N-Minute` PhotonTest has a clock for: 1, 2, 5, 10, 15, 20, 30 minutes, 1, 4, 8 hours; another size stops with an error). The run accepts this in `EntrySetup`, `SetupScore` and `ExitRule`, and `rt-audit` gives the same answer as the run. |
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

Strategy statistics such as `S.Equity` are supported only in a bounded set of fields; see
[PHOTONTEST_AND_REALTEST.md](PHOTONTEST_AND_REALTEST.md). On intraday bars `S.Equity` in a formula is refused (see
[12](#12-what-photontest-refuses)).

## 8. Strategy items

Every item in a Strategy or Template is mapped to PhotonTest, kept as a note, or refused. An unknown
item is refused. "Mapped" means PhotonTest runs it within the limits in
[PHOTONTEST_AND_REALTEST.md](PHOTONTEST_AND_REALTEST.md); values outside those limits are refused.

| Purpose | Items |
|---|---|
| Direction | `Side` (`Long` or `Short`) |
| Entry signal | `EntrySetup`, `SetupScore` (higher is taken first), `SetupSkip`, `EntrySkip`, `EntryScore`, `StrategyScore`, `DailySetup` |
| Entry orders | `EntryTime`, `EntryLimit`, `EntryStop`, `LimitExtra` |
| Exits | `ExitRule`, `ExitTime`, `ExitLimit`, `ExitLimitTime`, `ExitStop`, `ExitStopTime`, `ExitQty`, `ExitLimitQty`, `ExitStopQty` |
| Size | `QtyType` (`Shares`, `Value` or `Percent`; `Weight` with `DynamicSizing`), `Quantity`, `QtyFinal`, `QtyPrice`, `QtyRound`, `DynamicSizing`, `Weights`, `TargetNextOpen` and `TargetThisClose` (PhotonTest), `Allocation`, `StartPercent`, `Compounded`, `Reduce`, `EntryTradeValue`, `ExitTradeValue` |
| Limits | `MaxPositions`, `MaxSetups`, `MaxEntries`, `MaxPerTurn`, `MaxNewPos`, `MaxSameSym`, `MaxExposure`, `MaxGrossExp`, `MaxInvested`, `MaxLongExp`, `MaxLongInv`, `MaxShortExp`, `MaxShortInv`, `MaxNetExp`, `MinNetExp`, `MaxNetInv`, `MinNetInv`, `MaxNewExp`, `MaxNewInv`, `MaxSymExp`, `MaxCatExp`, `MaxCatInv`, `MinFreeCash`, `Category`, `MaxSameCat` |
| Costs | `Commission`, `Slippage`, `OpenSlip`, `CloseSlip`, `LimitSlip`, `StopSlip`, `FeesList`, `IgnoreDividends`, `FuturesMargin`, `RollCost`; `CashList` (dated deposits and withdrawals), `CashInOut` (a date formula's deposits, daily bars) |
| Short forms (PhotonTest) | `Hold`, `Symbols`, `Filter`, and the top-level `Default:` line; see [Short forms](#short-forms-photontest). `Ensemble`; see [Ensembles](#ensembles-photontest) |
| Other | `Using`, `BarSize` (the strategy's own bar size), `Session`, `Ambiguity`, `PriceRound`, `MarkToMarket` (False: closed-trade report equity, see PHOTONTEST_AND_REALTEST.md), `AllowMissingBar`, `AllowNoVolume`, `Tracker` |
| Kept as a note, no effect | `Notes`, `DebugEntry`, `DebugExit`, `DebugTargetStop`, `OrderExtra`, `OrderExtra1` to `OrderExtra9`, `OrderNote` |
| Refused | `GreedyScoring`, `ExitScore`, `CalendarSym`, `Collateral`, `CommCurrency`, `FeesInOut`, `HolidayList`, `MaxGrossInv`, `MaxSymInv`, `OrdersFile`, `OrdersMktAsLmtPct`, `TradeList` and the `TL...` items |

Notes on the common ones:

- `QtyType: Percent` with `Quantity: 10` means 10% of equity. `Shares` (the default) is a number of
  shares; `Value` is an amount of money. Without `Quantity` each position takes 100% of the account (or of the
  strategy's own allocation) with every `QtyType`, as in RealTest.
- `DynamicSizing: True` trades each symbol to the size that `Quantity` gives. It has no signal and no count of positions,
  so `EntrySetup`, `ExitRule`, `Side: Short`, `MaxPositions`, `MaxSetups` and `AllowNoVolume: False` stop the script there. To
  hold a few symbols only, give the others the target 0. A target below 0 is a short. Targets are sized on the account
  and trade whole shares, so another `Allocation`, `Compounded: False` or a `QtyRound` other than 0 or 1 stops too. Every
  symbol that is due trades on the same day; `MaxPerTurn` does not change that, as in RealTest.
- A target of `NaN` leaves the symbol as it is. That gives a no-trade band: `Quantity: IF(Abs(20 - 100 * Shares * C / S.Equity) > 2, 20, NaN)`
  buys 20 percent and trades again only when the position is more than 2 points away from it. In a target formula `Shares` is the
  held number (never below 0, a short has `Side` -1). Beside another strategy, with `StartPercent` below 100 or with a `BarSize` of its own, it runs on the slower engine.
- `TargetNextOpen:` and `TargetThisClose:` (PhotonTest extension, Rust core, backtests) give a `DynamicSizing: True`
  strategy two targets: the one it trades to at the next open (missing = hold through the open) and the one at this
  close. Give both or neither; `Quantity`, `EntryTime` and `ExitTime` are then not used. `QtyType: Weight` (also an
  extension, only with `DynamicSizing`) reads targets as fractions of equity: `0.25` is 25%, never divided by 100.
  A weights book (`docs/guides/WEIGHT_BOOKS.md`) gives both targets as columns.
- `Weights: Core` (PhotonTest extension) trades the weights of a `Node:` section; see [Nodes](#nodes-photontest).
- `Commission` is money per fill. A plain number is a fixed amount; a formula can use `Shares` and
  `FillPrice`, for example `0.0005 * Shares * FillPrice` for 0.05% of the traded value.
- `Slippage` is in price points: money per share or contract, a number or a formula.
- Leaving out `MaxPositions` means no limit on the number of positions.
- A strategy with its own `BarSize` decides on that bar size, for example a daily strategy in an
  hourly test. `BarsHeld` then counts that strategy's bars. `Weekly` and `Monthly` work on daily bars and on bars inside
  the day; they trade at the market, without stops and limits.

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
- `FillPrice` in `ExitStop` and `ExitLimit` is the price paid, from the day of the buy on.
- A trailing stop is `ExitStop: Highest(H, BarsHeld) * 0.97`, or shorter `HighSinceEntry * 0.97`; for a short `Lowest(L, BarsHeld) * 1.03`. It starts at
  the price paid: on the day of the buy the stop stands 3 percent from there, from the next day on it follows the highest high since the buy.
  `HHV`, `LLV` and the closes (`Highest(C, BarsHeld)`) work alike. Any other window over `BarsHeld`, such as `StdDev(C, BarsHeld)`, is empty on
  the day of the buy and stops the test. Write the stop into `ExitStop` itself, not into a `Library` item, and without `[1]`. With an entry
  at the close the first window is the day of the buy itself, its high before the buy included; write `HighSinceEntry` to start at the price paid.
- A price that is `NaN` (not available) places no order. It is not a market order.
- A price of exactly 0 is no price.
- `{TIF: Day}` after a price keeps the order working for the rest of the session. The default is
  one bar (`{TIF: Bar}`).
- `DaysHeld` is refused: it is not part of the script language. Use `BarsHeld`.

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

`StatsGroup: Name` lists strategies with `Using:` (one line or several) and puts shared limits on them. `Combined:` puts
limits on all strategies together. Supported limits include `MaxPositions`, `MaxSameSym`, `MaxSameCat`
(positions per `Category`, such as a sector), `MaxCatExp` and `MaxCatInv` (money per `Category`) and the exposure and investment caps (`MaxExposure`, `MaxInvested`, `MaxLongExp`, `MaxShortExp` and so on).
A limit PhotonTest does not support is refused by name.

`MaxSameSym: 1` allows one strategy of the group in a stock at a time. With `DynamicSizing` strategies the one that holds the stock may still
change its size or sell; another may buy it at its next decision after the sale.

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

Each of these is a **PhotonTest addition**. `photontest -check` names the
additions a script uses on one line, and `photontest -check --realtest` reports each one as an error.
That flag finds the known additions only; it says nothing about how any other tool runs the script. The
table is generated from the registry `photontest/rts_additions.py`.

<!-- generated:rts-additions -->
| Addition | Kind | RealTest form | What it does |
|---|---|---|---|
| Default data | behaviour | None: needs the PhotonTest engine | A script with no `Import` and no `DataFile` runs on your default data: `--data`, else the `PHOTONTEST_DEFAULT_DATA` environment variable, else the `default_data` setting. See [more](RTS_LANGUAGE.md#4-where-the-bars-come-from). |
| LongHistory | import field | None: needs the PhotonTest engine | `LongHistory: True` in an Import with `DataSource: Yahoo` puts simulated daily bars before the first real one of the funds that PhotonTest has a source for: 2x, 3x and inverse funds from the fund they multiply, others from their index or an older mutual fund. The report shades the simulated days and shows the results on real prices beside the full ones. Counts in tests only: order sheets and live trading use real prices alone. See [more](RTS_LANGUAGE.md#simulated-history-photontest). |
| Funding | setting | None: needs the PhotonTest engine | Perpetual-futures funding. `Funding: FundingFee` charges the funding rate column of the data on the value of each open position at each funding time. `Funding: <formula>` sets the amount per share, for example `FundingFee * 2` to test higher funding. `Funding: StoreValue(funding, rate_x_mark)` charges a catalog event dataset (rate times settlement mark) on the bar each settlement ends in, and stops when a settlement is unknown. Available rates are charged by default unless a Commission formula already uses a funding item. `Funding: 0` turns automatic funding off. See [more](PHOTONTEST_AND_REALTEST.md#2-only-in-photontest). |
| EMAPrecision | setting | None: needs the PhotonTest engine | The EMA precision, in percent, that sets how many bars an inline `EMA`, `ATR`, `RSI` or `ADX` reads: w = round(ln(p/100 × L/2) / ln(1 − 2/(L+1))), with L = n for EMA, 2n for ATR and RSI, 3n for ADX. The default p is 0.005. `EMAPrecision: 0` reads the whole history. Engine option `rt_ema_precision_pct`. See [more](PHOTONTEST_AND_REALTEST.md#2-only-in-photontest). |
| Calendar | setting | None: needs the PhotonTest engine | The exchange calendar, for example `Calendar: NYSE`. Period ends such as `EndOfWeek` then see holidays: with Good Friday off, Thursday ends the week. Engine option `calendar`; giving the option a different value is an error. Without the line, period ends follow Monday to Friday. See [more](PHOTONTEST_AND_REALTEST.md#2-only-in-photontest). |
| AccountType: Cash | behaviour | None: needs the PhotonTest engine | `AccountType: Cash`: the account never borrows to buy. A buy that costs more than the account's cash, its commission included, is cut to the shares the cash pays for at the fill price (rounded down by `QtyRound`, also with `Reduce: False`), and dropped when that is nothing. A sale's proceeds pay for buys from the same open on. It does not limit short sales. Without the line, or with `AccountType: Margin`, buys may borrow without limit. See [more](PHOTONTEST_AND_REALTEST.md#2-only-in-photontest). |
| Dividends | setting | None: needs the PhotonTest engine | `Dividends: True` pays the data's dividend column (cash per share) on each ex-date: a long receives shares times the dividend and a short pays it. Engine option `corporate_action_policy`. See [more](PHOTONTEST_AND_REALTEST.md#2-only-in-photontest). |
| IdleCash | setting | None: needs the PhotonTest engine | `IdleCash: TBill` pays interest on the cash no position uses, at the yield of the 13-week US Treasury bill (free from Yahoo, `^IRX`) of the day before. `TBill - 0.5` pays half a percent a year less, and `4` pays a fixed 4 percent a year. The interest is in the account's curve and has its own line in the report. Strategies need no `Compounded: True`. Tests only: live, the broker pays its own interest. Rust core only. See [more](PHOTONTEST_AND_REALTEST.md#2-only-in-photontest). |
| CurrencyCost | setting | None: needs the PhotonTest engine | `CurrencyCost: 3` beside `Currency`: each purchase and sale in another currency than the account's costs 3 basis points of its amount, added to the commission. Without the line changing money is free. Rust core only. See [more](RTS_LANGUAGE.md#an-account-in-another-currency). |
| ShrinkToFit | setting | None: needs the PhotonTest engine | `ShrinkToFit: 25`: an entry that would break a `Combined` exposure cap (`MaxSymExp`, `MaxExposure`, `MaxNetExp`, `MinNetExp`) is cut to the room left under it instead of dropped. The room counts the positions and every working order. The order never gets bigger than its `Quantity`, and it is still dropped when the room is below the given percent of it. Without the line an order that does not fit is dropped whole. Rust core only; paper and live run it too. See [more](PHOTONTEST_AND_REALTEST.md#2-only-in-photontest). |
| TaxRates | setting | None: needs the PhotonTest engine | `TaxRates: 37, 20` also shows the results after tax: 37 percent on gains held up to one year, 20 percent on longer ones. `TaxRates: 25` is one rate for all. No trade and no other number changes. See [more](RTS_LANGUAGE.md#after-tax-photontest). |
| Budget | statsgroup field | Shorthand: imported as plain RealTest text | `Budget: 40` on a StatsGroup scales each member's sizing rule to 40 percent: its `Quantity` becomes `(q) * (40 / 100)` at import, and so do the targets of a weights strategy. It reserves no capital; caps and statistics stay book-relative. See [more](PHOTONTEST_AND_REALTEST.md#2-only-in-photontest). |
| MaxFillExp | statsgroup field | None: needs the PhotonTest engine | `MaxFillExp: 12.5` on a StatsGroup (or `Combined`) caps the members' open positions plus each new fill at 12.5 percent of equity, checked when an entry fills, not when its order is placed: resting orders never count, and fills in one bar see each other. A fill that does not fit is refused (`max_fill_exposure`). Held positions count at the decision close, this bar's fills at their fill price. Rust core only; live and paper trading refuse it. See [more](PHOTONTEST_AND_REALTEST.md#2-only-in-photontest). |
| FillShrink | statsgroup field | None: needs the PhotonTest engine | `FillShrink: 50` beside `MaxFillExp`: a fill that does not fit is cut to the room left instead of refused, never above its order, and still refused when less than 50 percent of it fits. Rust core only. See [more](PHOTONTEST_AND_REALTEST.md#2-only-in-photontest). |
| Using: @Group | statsgroup field | Shorthand: imported as plain RealTest text | `Using: @Dips, Trend` in a StatsGroup lists the members of StatsGroup `Dips` plus `Trend`. The names are filled in at import; only members are copied, not caps or Budget. See [more](PHOTONTEST_AND_REALTEST.md#2-only-in-photontest). |
| Default template | top section | Shorthand: imported as plain RealTest text | `Default: Base` on its own line: every Strategy and Benchmark without `Using:` uses Template `Base`. Lowered at import to `Using: Base`. See [more](RTS_LANGUAGE.md#short-forms-photontest). |
| Offsets | top section | None: needs the PhotonTest engine | Offset portfolios: the book runs once per `mNN` line on bars that close NN minutes before the round hour or day (built from the Import's 5- or 10-minute bars), each with its own Parameters values and `Weight`, and the offsets are combined on the real clock (`Rebalance: Continuous` or `None`) beside a `Compare` run. `photontest -test SCRIPT --offset m20` runs one offset alone. See [more](RTS_LANGUAGE.md#offsets-photontest). |
| Node | top section | None: needs the PhotonTest engine | `Node: Core` builds a weights tree from installed blocks: `Parts:` (other Nodes and `Leaf("module:function", ...)` columns, each with an optional weight), `Slot:` (a daily slot, or clock times on minute bars), `Combine:`, `Overlays:` and, on the root Node, `EventOverlays:`. A strategy trades it with `Weights: Core`. The same records as Python `photontest.tree`; leaves follow the trust rule of `Column()`. A Node may hold a whole script, `Script("file.rts", ...)`, as its only part (a weights script nests as its Nodes). Backtests; live configs load it with `photontest.tree.from_rts`. See [more](RTS_LANGUAGE.md#nodes-photontest). |
| Weights | strategy field | None: needs the PhotonTest engine | `Weights: Core` makes the strategy trade the weights of the Node `Core`, whatever its slot. It stands for `DynamicSizing: True`, `QtyType: Weight` and the target fields (`TargetNextOpen: Core` and `TargetThisClose: Core` for a daily slot, a target at the next bar's open for clock times); for a daily slot those lines still work without it, and giving both is refused. See [more](RTS_LANGUAGE.md#nodes-photontest). |
| Hold | strategy field | Shorthand: imported as plain RealTest text | `Hold: While X` is `EntrySetup: X` plus `ExitRule: not (X)`: hold while X is true. `Hold: Overnight` is `ExitRule: 1` plus `ExitTime: NextOpen`. Lowered on the block's own items, before its template. See [more](RTS_LANGUAGE.md#short-forms-photontest). |
| Symbols | strategy field | Shorthand: imported as plain RealTest text | `Symbols: QQQ 2, SPY 1` trades only those symbols: the EntrySetup becomes `InSet(Symbol, $QQQ, $SPY) and (E)`, and weights split the Quantity: `(q) * IF(Symbol = $QQQ, 2 / 3, 1 / 3)`. Weights are optional. See [more](RTS_LANGUAGE.md#short-forms-photontest). |
| Ensemble | strategy field | Shorthand: imported as plain RealTest text | `Ensemble: N, Cut` makes one strategy per combination of the listed Parameters' values (`index_dip__N2_Cut10`, ...), each with its `Quantity` divided by the number of copies; a StatsGroup named after the block holds the copies. Data items that read an axis get one copy per value. See [more](RTS_LANGUAGE.md#ensembles-photontest). |
| Ensemble() | function | Shorthand: imported as plain RealTest text | `Ensemble(10, 15, 20)` inside a strategy item or a Data item it reads: one copy per value, as with `Ensemble:`, without a Parameters line. The same call text is one axis. See [more](RTS_LANGUAGE.md#ensembles-photontest). |
| Filter | strategy field | Shorthand: imported as plain RealTest text | `Filter: F`, usually in a template, is ANDed into each strategy's EntrySetup: `(F) and (E)`. A strategy's own Filter replaces the template's. See [more](RTS_LANGUAGE.md#short-forms-photontest). |
| Formula caps | statsgroup field | None: needs the PhotonTest engine | A StatsGroup's `MaxPositions`, `MaxExposure`, `MaxNetExp` or `MinNetExp` may be a formula, evaluated once per bar on the book at the decision close. See [more](PHOTONTEST_AND_REALTEST.md#2-only-in-photontest). |
| Tracker: True | strategy field | None: needs the PhotonTest engine | Runs the strategy as a standalone tracker. The `Visible` and `Hidden` tracker forms are accepted too. See [more](PHOTONTEST_AND_REALTEST.md#2-only-in-photontest). |
| EntrySkipEachBar | strategy field | None: needs the PhotonTest engine | `EntrySkipEachBar: True`: a daily strategy's resting entry checks `EntrySkip` on every intraday bar it waits, on the previous bar's close and the intraday clock, and is cancelled when it holds. Without it, `EntrySkip` is checked once, on the decision bar. See [more](PHOTONTEST_AND_REALTEST.md#2-only-in-photontest). |
| Book totals bars back | syntax | None: needs the PhotonTest engine | `Combined(PositionSum(...))[k]` (also `OrderSum` and an item built from them) is the book total at the close `k` bars back. Any other bars-back read of the book is refused. See [more](PHOTONTEST_AND_REALTEST.md#2-only-in-photontest). |
| StdDev(S.NetPct, n) | function | None: needs the PhotonTest engine | The volatility of equity: the population standard deviation of the scope's `S.NetPct` over the last `n` completed bars. See [more](PHOTONTEST_AND_REALTEST.md#2-only-in-photontest). |
| IsStopLimitFill | function | None: needs the PhotonTest engine | `IsStopLimitFill` in a Commission or Slippage formula is 1 for a stop or limit fill and 0 for a market fill, so one cost item can price both exit kinds. See [more](PHOTONTEST_AND_REALTEST.md#2-only-in-photontest). |
| StoreValue | function | None: needs the PhotonTest engine | `StoreValue(premium_1h, close)` reads a field of a catalog dataset (the PhotonData client's `datasets()`) on each bar: the latest record published by the bar's close (an event dataset: the sum of the events during the bar), known only at that close, like `C`. A coarser clock reads each completed period (an interval value at its last bar, an event sum); a forming period is refused; live and paper trading refuse it. See [more](RTS_LANGUAGE.md#datasets-photontest). |
| Column() | function | None: needs the PhotonTest engine | `MomZ: Column("lab.features:momentum_z", lookback = 60)`, as a whole Data item, makes a column from a trusted Python function marked `@pt.column` (offered by an installed package, or its module listed in `PHOTONTEST_TRUSTED_COLUMN_MODULES`). It runs before the bar loop on the test bar size, and formulas read `MomZ` like any other column. `-check` never imports the function. Look-ahead checks are opt-in in backtests and always on in live and paper trading. See [more](RTS_LANGUAGE.md#columns-photontest). |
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
| `&`, `\|`, `&&`, `\|\|` | Not part of the script language. | `and`, `or` |
| `DaysHeld` | Not part of the script language. | `BarsHeld` |
| `DateBars(date)` | It looks at bars after today (look-ahead). | |
| `FwdRet`, `FwdVol`, `Barrier` outside a `Learn` target | They read later bars (look-ahead). | A [`Learn(target = ...)`](#learn-photontest) item. |
| `S.Equity` or `Combined(S.Equity)` in a formula on intraday bars | On intraday bars they would read later bars of the day (look-ahead). | Size with `QtyType: Percent`. |
| `KAMA`, `AEMA`, `AESD`, `ICDF`, `Random` and `RandomSeed` | Not supported yet. | Compute the values elsewhere and read them as data. |
| `#OnePerDate x`, `#SlowCalc` | Not supported yet. | |
| A window length that changes by bar, or a Library argument used as a window length | Not supported. | A fixed number or a parameter. |
| A Data item that is only `NaN` | Its meaning as a missing value cannot be kept. | |
| A strategy that trades on `TestData` | TestData is not run. | Move the formula to `Data`. |
| Unknown sections, settings or strategy items | Nothing should be dropped silently. | |
| A line that would be lost, an item or a group written twice | It would not count. See [2](#2-script-layout). | `Name: value`, once |
| `Combined(Shares = 0)`, or `Shares = 0` beside another condition inside `Extern(...)` | The number of shares is not known inside a formula of the entry signal. | `Extern(@Name, Shares = 0)` as a condition of its own; `Name` is a strategy or a StatsGroup |
| The Settings and strategy items listed as refused in [5](#5-settings) and [8](#8-strategy-items) | No settled mapping yet. | |
| `WalkForward` | Not supported. | `-optimize` |
| Data providers other than Yahoo | PhotonTest reads Yahoo and your own CSV or Parquet files. | Export the bars to CSV, or use `DataSource: Yahoo`. |

PhotonTest also keeps every run causal: a decision never uses a price or value that was not known at
that moment. Where a formula or an order would need a later value, PhotonTest refuses or waits for the
finished bar. The cases are listed under "PhotonTest's own rules" in
[PHOTONTEST_AND_REALTEST.md](PHOTONTEST_AND_REALTEST.md#3-photontests-own-rules).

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
// expect-error: this is a strategy element, not a Settings item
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
