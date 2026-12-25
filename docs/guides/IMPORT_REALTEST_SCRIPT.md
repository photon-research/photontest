# Import a RealTest script

This guide takes one RealTest `.rts` script from audit to a finished PhotonTest
run, using the normal importer. It shows what the importer refuses and why, which
engine options it sets, and how to run the result.

It needs only the installed package.

PhotonTest imports a bounded subset of the RealTest script language and runs it with
its own rules. It is not a drop-in replacement; see [`LIMITATIONS.md`](../LIMITATIONS.md)
and [PhotonTest and RealTest-style scripts](../PHOTONTEST_AND_REALTEST.md).
PhotonTest is not affiliated with RealTest or its maker.

## 1. A script and its data

Work in an empty folder. Create the price file with this Python snippet (it writes
`prices.csv`, 300 business days for five made-up symbols):

```python
import numpy as np
import pandas as pd

rng = np.random.default_rng(7)
dates = pd.bdate_range("2023-01-02", periods=300)
rows = []
for symbol in ["AAA", "BBB", "CCC", "DDD", "EEE"]:
    close = 50 * np.exp(np.cumsum(rng.normal(0.0004, 0.015, len(dates))))
    open_ = close * (1 + rng.normal(0, 0.003, len(dates)))
    rows.append(pd.DataFrame({
        "Date": dates.strftime("%Y-%m-%d"), "Symbol": symbol,
        "Open": open_.round(2), "High": (np.maximum(open_, close) * 1.005).round(2),
        "Low": (np.minimum(open_, close) * 0.995).round(2), "Close": close.round(2),
        "Volume": 1_000_000,
    }))
pd.concat(rows).to_csv("prices.csv", index=False)
```

Save this script beside it as `momentum.rts`:

```text
// Small daily momentum script for the PhotonTest import guide.
Import:
    DataSource: CSV
    CSVFields: Date,Symbol,Open,High,Low,Close,Volume
    CSVFile: ?scriptpath?\prices.csv
    StartDate: Earliest
    EndDate: Latest
    SaveAs: ?scriptpath?\prices.rtd

Settings:
    DataFile: ?scriptpath?\prices.rtd
    StartDate: 2023-06-01
    EndDate: 2024-02-23
    BarSize: Daily
    AccountSize: 100000

Strategy: Momentum
    Side: Long
    EntrySetup: C > MA(C, 50) and ROC(C, 20) > 0
    SetupScore: ROC(C, 20)
    ExitRule: C < MA(C, 50)
    EntryTime: NextOpen
    ExitTime: NextOpen
    QtyType: Percent
    Quantity: 30
    MaxPositions: 3
    Commission: 0
    Slippage: 0
```

PhotonTest reads the CSV named by the `Import` section; it does not read `.rtd` files.

## 2. Audit before running

```bash
photontest rt-audit momentum.rts
```

The audit lists every construct with one class: `first-class`, `translated`,
`recipe-required`, `live-rejected` or `unsupported`. For this script nothing is
`unsupported`, so the command exits with status 0. Add `--json` for
machine-readable output. The command exits with status 2 when anything is
`unsupported`, unless you pass `--allow-unsupported`.

The `recipe-required` line for `Import` is expected: PhotonTest keeps the Import
settings as metadata and uses the CSV they name.

## 2b. Check without running

```bash
photontest -check momentum.rts
photontest -check momentum.rts --json
```

`-check` runs the same compiler as `-test` (parse, import, the script checks a
run makes) but never reads bars: it only checks that the data sources exist and
reads their header (CSV) or schema (Parquet). Each problem is one line,
`FILE:LINE:COL: severity: message`, pointing into the script (or into the
`Include` file that holds the item). With `--json` the same list comes back as
`{file, line, col, end_line, end_col, severity, code, message}` rows. Codes
starting `script.` are problems in the script; codes starting `data.` are
problems with its data (a missing file, no data at all, a missing funding
column). Warnings include ignored settings and PhotonTest extensions. The exit
status is 2 when there is an error. A run refused for the same reasons prints
the same `FILE:LINE:COL` lines (`photontest -test ... --json` returns them under
`diagnostics`).

## 3. What is refused, and why

The importer stops, rather than guess, when a script uses something it cannot run
the way RealTest would. Save this as `held.rts` beside the CSV:

```text
Import:
    DataSource: CSV
    CSVFields: Date,Symbol,Open,High,Low,Close,Volume
    CSVFile: ?scriptpath?\prices.csv
    SaveAs: ?scriptpath?\prices.rtd

Settings:
    DataFile: ?scriptpath?\prices.rtd
    BarSize: Daily
    AccountSize: 100000
    RandomSeed: 7

Strategy: HoldTen
    Side: Long
    EntrySetup: C > MA(C, 50)
    ExitRule: DaysHeld >= 10
    QtyType: Shares
    Quantity: 100
```

`photontest rt-audit held.rts` exits with status 2 and marks both `DaysHeld` and
`RandomSeed` as `unsupported`:

- `DaysHeld` is not part of the script language, so the importer refuses it. Use
  `BarsHeld`.
- `RandomSeed` is refused because PhotonTest does not support random numbers in
  scripts yet.

Refusals include syntax that is not part of the script language, settings and forms
PhotonTest does not support yet, and unknown settings.
[PHOTONTEST_AND_REALTEST.md](../PHOTONTEST_AND_REALTEST.md#4-not-supported) lists the
refused forms with their reasons. Known settings with no PhotonTest effect are
accepted with an explicit "ignored" note, including output/workflow settings
(`Save...`, `Orders...`, scan and optimize settings). This policy applies only to
known settings; unknown, invalid or unsupported names still refuse. PhotonTest produces its own results and does not
launch RealTest workflows.

## 4. Load and inspect the effective options

The normal loader is `photontest.loader.load_with_notes`. It returns the imported
portfolio and every note, and raises `ConfigError` listing all refusals when there
is any. Loading `held.rts` raises that error; `momentum.rts` loads:

```python
from photontest.loader import load_with_notes

config, notes = load_with_notes("momentum.rts")
for note in notes:
    print(f"[{note.level}] {note.path}: {note.message}")
print(config.engine_options)
```

The notes say which CSV is used and that the start date keeps earlier rows as
indicator history:

```text
[info] _portfolio.import.CSVFile: Using local source .../prices.csv; native RTD output is superseded by the declared Import CSV
...
[info] _portfolio.settings.StartDate: Retaining local source history from 2023-01-02 for warmup; test window is 2023-06-01 through 2024-02-23
```

`config.engine_options` holds the engine options the import produced. For this
script they include:

| Option | Value | Why |
|---|---|---|
| `analysis_start`, `analysis_end` | `2023-06-01`, `2024-02-23` | The test window from `StartDate`/`EndDate`. Earlier CSV rows still feed indicators. |
| `qty_round_step` | `1.0` | Whole shares, the default when `QtyRound` is absent. |
| `fee_model` | `commission` | Commissions are charged as a separate cash cost. |
| `liquidate_on_end` | `True` | Positions still open on the last bar are closed. |
| `allocator_mode`, `selector_mode`, `rt_selection_mode` | `realtest`, `realtest`, `turns` | RealTest-style candidate selection and allocation. |
| `rt_source_lifecycle` | `True` | Held positions keep their last close across missing rows. |

The other keys are further RealTest-compatibility switches; all options are
described in [`ENGINE_OPTIONS_QUICK_REF.md`](../reference/ENGINE_OPTIONS_QUICK_REF.md).
Only what the script states, plus these import defaults, is applied: no desktop
RealTest Settings Panel values are inherited. `config.initial_capital` comes from
`AccountSize` and `config.data_source` is the CSV path.

## 5. Run it

```python
import photontest as pt
from photontest.app_services.adapters.photontest_adapter import build_advanced_strategies_from_config
from photontest.loader import load_with_notes
from photontest.realtest_execution import load_ohlcv_csv

config, notes = load_with_notes("momentum.rts")
data = load_ohlcv_csv(config.data_source)
strategies = build_advanced_strategies_from_config(config)
result = pt.run_backtest(
    strategies, data, initial_capital=config.initial_capital, options=config.engine_options,
)
print(pt.summary(result))
print(pt.trades_frame(result)[["symbol", "entry_date", "exit_date", "shares", "pnl"]].head())
```

`load_ohlcv_csv` reads a RealTest-style CSV (`Date`, `Symbol`, `Open`, ...) into
PhotonTest's data shape. Pass `config.engine_options` unchanged: they are what make
the run follow the script. Reading the result is covered in the
[quick start](QUICK_START.md#6-reading-the-results).

### Scripts without `Import`: the default dataset

A script with no `Import` section and no `Settings DataFile` runs on a default
dataset. The first of these wins:

1. `--data PATH` on the command line (`-test`, `-scan`, `-optimize`, `-orders`,
   `-check`), or the `data` argument of `run_rts`;
2. the environment variable `PHOTONTEST_DEFAULT_DATA`;
3. `default_data` in `~/.photontest_gui/settings.json`.

Each is a CSV or Parquet path, or a mapping such as
`{"kind": "parquet", "path": "/data/binance_1h.parquet", "timeframe": "1h", "bar_label": "start"}`
(`kind` is `csv`, `parquet` or `flexdata`; `flexdata` takes `symbols`, `universe`
and `market` instead of `path`; `funding_column` names the funding-rate column).
The data's `timeframe` is also the test's bar size unless `Settings BarSize` says
otherwise. A script's own source always wins: a named `CSVFile` that is missing
is still refused (bind it with `--bind`). `EndDate: Latest` resolves to the last
bar of whichever source is used. Every run names the data it read (path, origin,
rows, symbols, first and last bar, file size and time) in its output and under
`data` in `--json`.

### `Settings Funding` (PhotonTest extension)

`Funding: FundingFee` charges perpetual funding on every open position:
each bar a long pays `Shares x Funding` (a short receives it). `FundingFee` is
the data's funding rate (`funding_rate` or `funding` column) times `C`;
`Funding: <formula>` is any bar formula for the amount per share, for example
`Funding: C * Extra` with the rate in an `Extra` column, or `FundingFee * 2` to
stress it. Position and portfolio variables are refused in it, and a
`FundingFee` with no funding column is refused (funding is never silently
zero). It is a PhotonTest addition; RealTest has no such setting. Trades carry
`funding_accrual`, and the run summary prints the total.

### How many tries, and a sealed holdout (PhotonTest extension)

The best of many tries looks good by luck. So `-test`, `-optimize`, a script sweep and a walk-forward count what they
try, in one file on your computer (`~/.local/share/photondesk/trial_registry.db`). It holds a code for the script's rules
and numbers, the Sharpe and the dates, never the script or the prices. Nothing leaves the computer. A run prints:

```text
tries of this script: 55
```

- Tries count together while the script keeps its rules and its data file name. A new number, date, binding or engine option
  is another try, and so is a binding that leads to another file. A new script name, a comment or fresh prices are not. A changed rule starts a new count. The count is
  kept per computer.
- The same setup counts once, whichever tool ran it. A run that the engine stopped counts as tried, not as finished.
- `--no-trial-log` (`run_rts(..., trial_log=False)`) leaves a run out; `PHOTONTEST_TRIAL_REGISTRY_PATH=off` switches it off
  for the app too. `--trial-log PATH` counts in another file. Records written before this count existed stay in
  the file.
- A count file that is busy or cannot be written gives a note. It never stops or slows the test. The date of days set aside
  matters more: it is waited for up to 5 seconds. A date that cannot be set then stops the run. One that cannot be read lets
  the run go on, and its first line says that the whole period is shown.
- `--holdout-start DATE` sets the days from DATE on aside. This run and every later Test, Optimize, script sweep,
  walk-forward, alone run, book report, Learn check and `photontest reference make` of the script stops on the bar before DATE, before anything is
  prepared, and its first line says so. PhotonDesk does not show an earlier full-range Test again either. `EndDate: Latest`,
  `NumBars` and the `?StartDate` and `?EndDate` they set come from the last bar before DATE, as on a file cut there; Import
  `RemoveLatest` drops the last day before DATE. Order sheets and Scan read today's bars and say
  so. A run of a part of a book (one strategy picked) follows the date of the whole book.
- The date belongs to the project: a script is recognised by its rules or by its file, so a rename keeps the days aside, and
  so does a changed rule in the same file. A new name and new rules at once cannot be recognised. `--new-project` starts over
  for a completely new script saved under an old name; it is refused for the rules the days were set aside for.
- "Already viewed" means that an earlier counted run of the project showed days from DATE on. They are no unseen test.
- `--open-holdout "REASON"` (`-test` only) shows those days alone, once, for this one setup: indicators are warm, the
  account starts flat on DATE and every statistic covers the held-out days. The opening is recorded when the result
  and its files are ready, so a run that fails uses up nothing, and it adds no try. A
  second one is refused unless `--reopen` is given, and that one is recorded too. Later runs still stop before DATE. The date
  is fixed; after a run has shown the days, a new date after the last day seen can be set.
- There is one date per script on a computer, also for runs with `--trial-log PATH` or `--no-trial-log`. With the latter,
  `--holdout-start` cuts that one run only.
- A Parent (daily) timeframe source and an offset set cannot leave days out yet, so they are refused while days are aside.
  An offset set is not counted either.
- `--json` adds `trial_log`: `registry_key`, `n_trials`, `n_sharpes`, `history`, `n_comparable`, `sharpe`, `years`,
  `luck_sharpe`, `holdout_start`, `holdout_opened`, `holdout_opening`, `holdout_viewed`, `holdout_note`.

### Questions about one result (PhotonTest extension)

`photontest robust SCRIPT` (`pt.robust(script, ...)` in Python, the same answers as plain data) runs the script as `-test` does,
with the same data, bindings and core, and days set aside left out. It says first how long it takes, then prints one line per
question: "fine" or "look closer", and the number that says why. "No answer" gives the reason. There is no overall grade.
`--tables` also prints the table and the notes behind each line, `--output DIR` writes them all as one page. Ctrl+C keeps the
answers so far.

| Answer | What it does | "Look closer" when |
|---|---|---|
| Sensitivity to these settings | Up to 50 distinct nearby settings, drawn before any result is seen. Each number moves within 20%, whole numbers by at least 1; they stay whole and never reach 1 or 0. One that never trades is counted on its own | the script's own setting is among the best 5%, or 1 in 10 nearby ones never trades; or 1 in 10 of those that trade loses money; or the middle one makes less than half |
| Its numbers, chosen by the past | One more run. Its numbers change each January to those of the nearby settings, or its own, that had the best Sharpe until then; older years weigh less. It keeps what it holds over the change. The first choice comes after three years of trades. Not asked when there is no number to move | since the first choice it made less than half of the script as written, or nothing |
| Another day of the month or week | Only for a script whose rules use `EndOfMonth` or `EndOfWeek`: the run again with that day 5, 10 and 15 sessions before the month's last, or on Monday to Thursday. Every rule that names the word moves, entries and exits alike, and still acts at the last bar of its day. Left out when the script or its data have a name of their own such as `DayOfWeek` | the middle one of the other days makes less than half |
| Higher costs | The run again with every execution cost (Commission, Slippage, OpenSlip, CloseSlip, LimitSlip, StopSlip) at 2, 3 and 5 times. It shows the costs paid, so you see that they rose. A script without costs gets 5, 10 and 20 basis points a side | the script has no costs, or no profit is left |
| Without the best five trades | The closed trades' profit without the best five, and their share of all winning trades' profit; the same for the five largest by share of the start-of-day balance (deposits of that day included); the profit without the best symbol; and the yearly return with the five best days, or the best year, at zero | they made more than half of the winners' profit, or nothing is left |
| The same holdings, later | Each day's closing holdings meet the prices of 1, 5, 21 and 63 days later: the same sizes and mix, reckoned from close to close without costs. Then the range of 22 to 126 days later. No run is made for it. Daily bars only. A table without a line: for a script that enters at a limit or holds for days, a day later is another strategy | never |
| Resamples of this run | 1,000 histories of days drawn in blocks from this run. A block can repeat or be left out. Days add up as the script's own returns do. Return, worst fall, Sharpe and the longest wait for a new high. It says nothing about new markets | more than 1 in 20 lose money |
| Market exposure | Yearly return and worst fall beside one benchmark and beside that benchmark held every day at the script's average net exposure (`SPY at 89%`); what each made in the benchmark's five deepest falls; beta and correlation. Each return runs from one shared day to the next: the script's own `Benchmark:`, else SPY when the data hold it, or `--benchmark SYMBOL` | neither its yearly return nor its Sharpe is above that of the benchmark held as much |
| How much money fits? | From which account size on half of a symbol's orders are more than 1% of what that symbol usually trades in a day (the median of the 20 days before the order), about four minutes of trading: for the symbol that is full first and the next four. Then the size at which one in twenty of all orders of the script is, with a table by account size. It reads the orders of the last five years, or the last 100. No run is made for it | the run's own account grew beyond the smaller of these sizes, or the orders are that large at any account |

- **How much money fits** counts everything the script buys, or sells, of one symbol in one day as one order, at the share of the
  account it had that day. Orders of a fixed size (`QtyType: Shares` or `Value` with a number, an `Allocation` in dollars) do not grow
  with the account, and the answer says so. It says nothing about costs. At the open or the close less trades than in the whole day, so
  the same order weighs more there. Prices and volume must be adjusted for splits alike; prices adjusted for dividends too make old
  orders look a little larger than they were. Futures compare contracts with contracts. Crypto volume is read in coins,
  as exchanges give it; Yahoo gives dollars, which is allowed for with `yahoo:` symbols. Without volume there is no answer.
- It moves at most eight numbers by itself: lengths and limits in Data, Library, entry and exit formulas, and Parameters used
  there; the 20 of `MA20` counts too. It never picks 0, 1, sizes, costs, list numbers or Settings. The list an `Ensemble` runs
  stays as written; of any other Parameters list the value in use moves. `--vary NAME` (repeat it) names others: a Parameter, or a name from
  `photontest.rts_variants.list_numbers(script)`. The answer says what it moved, and the command prints the names for `--vary`.
- **The same holdings, later** says how much the day of a decision matters to what the closing holdings earn. Holdings are only moved
  later: moved earlier they would sit on the prices they were chosen by. The entry, the size and the exit move together. It stops at the first day on
  which the closed trades do not add up to the engine's own exposure (a position still open at the end, for one), and gives no answer when the daily returns of the closing holdings correlate less than 0.8
  with the run's own. It says nothing about delays within a day.
- **`SPY at 89%`** is one share of the money in the benchmark on every day: the average of the script's long minus short at the
  close, as a part of the money its returns are of. When to hold more is the script's own doing, so the benchmark does not copy it.
  Bonds, gold and cash funds count in full, so it is the same money, not the same risk. No costs, interest or borrowing: above 100% that
  flatters the benchmark. A script that is flat at the close, or as much long as short, has no such column.
- Nearby settings and other days count as tries of the script (see above). Cost steps do not: nobody picks one.
- Costs that stay as written: borrowing and short interest, dividends, funding, roll costs and fee lists. Funding charged inside
  a Commission formula rises with it, and the answer says so.
- `--copies N`, `--workers N` (2 by default), `--output DIR` (the page `robust.html`) and `--json`. A script with an `Offsets:`
  section is refused for now.

### What happened after a formula (PhotonTest extension)

`photontest signal SCRIPT` (`pt.signal(script, item=None, bars=(1, 5, 20))` in Python) shows what prices did after the script's
formula, before you build rules around it. It reads the first `SetupScore`, else the first `EntrySetup`; `--item NAME` names a
Data or Library item, `STRATEGY.SetupScore` or `STRATEGY.EntrySetup`. `--output DIR` writes the page `signal.html`, `--json`
prints the data.

- **The outcome** starts at the price the script's entry gets: the next bar's open, the signal bar's close (`ThisClose`) or the
  next bar's close (`NextClose`), and lasts whole bars at the same price. A strategy that enters with a limit or a stop is
  refused, because its price depends on the bar; name the formula as a Data item then. A named item starts at the next open.
- **Later bars:** the values come from the preparation a Test makes. The formula is evaluated again on data cut at 40%, at 70%
  and two bars before the end. A value that changes has read later bars, and the report is refused. Days set aside stay out.
- **Values from outside the prices** (events, a DataValueFile, extra columns, Python columns) are taken as known at the close of
  their bar, and the answer says "timing not verified". Events that all have a `Time` are placed on the first bar that could know
  them, so they are not marked.
- **A number** (every SetupScore) ranks the symbols on each bar, among the values known then: in tenths from 50 symbols, fifths
  from 20, thirds from 9, below that the lowest and the highest one. You see the average return of each group, highest minus
  lowest, the rank correlation (from 5 symbols), how much of both groups is replaced, what is left after twice the costs of
  replacing them, and each year.
- **A condition** (every EntrySetup, and an item that compares or joins with AND, OR, NOT) is an event return comparison: the
  return after it against the other symbols on the same bars, averaged by date first, and the path from 5 bars before to 20
  after. The report says how many dates have another symbol to compare with. With a single symbol its other days are the
  comparison. The line after costs follows the side of the script's trade.
- **Costs** are what a fill costs in the script's own Test, run once as written and once with every cost doubled. When that differs
  more than four times from fill to fill, one rate cannot stand for it and there is no line after costs.
- **The error** is a Newey-West standard error with Bartlett weights over 4 times the outcome's length, widened for that window
  (Kiefer and Vogelsang 2005) and for dates that lie in few separate stretches (t distribution), so overlapping outcomes count
  once. None is shown below 20 dates or 5 separate stretches.
- **Dead and missing symbols:** a missing price stays missing and is counted. A delisting pays its `delist_price`, else the last
  close, and only for a position still held at the settlement.
- "Look closer" names a reason: money and rank correlation disagree, one year makes more than half of it, few separate dates,
  or it earns less than twice the cost. A formula on another bar size, one that
  reads a `Learn`, and a script with `Offsets:` are refused.
- **Dated events** (`Event(...)` from an event file) have a comparison of their own, described below.

### The days around earnings, news or any dated event (PhotonTest extension)

You have a list of dates by symbol and want to know what the price does before them, on the day and after. Put the dates in a
file and ask `photontest signal`. This makes a small example, 30 made-up stocks that all report in the same weeks. Each opens 3%
higher on its day and gains another 0.1% on each of the next five days:

```python
import numpy as np
import pandas as pd
import pandas_market_calendars as mcal

rng, stocks = np.random.default_rng(8), [f"STK{i}" for i in range(30)]
days = mcal.get_calendar("NYSE").valid_days("2021-01-04", "2023-12-29").tz_localize(None)
report = np.zeros((len(days), 30))
for quarter in range(20, len(days) - 40, 61):
    report[quarter + rng.integers(0, 12, 30), np.arange(30)] = 1
moves = rng.normal(0, 0.003, report.shape) + rng.normal(0, 0.008, (len(days), 1))  # each stock, and the market
for later in range(1, 6):
    moves[later:] += 0.001 * report[:-later]
close = 50 * np.cumprod((1 + moves) * (1 + 0.03 * report), axis=0)
opens = np.vstack([close[:1], close[:-1]]) * (1 + 0.03 * report)
at = pd.MultiIndex.from_product([days.strftime("%Y-%m-%d"), stocks], names=["Date", "Symbol"])
bars = pd.DataFrame({"Open": opens.ravel(), "Close": close.ravel(), "Volume": 1_000_000}, index=at)
bars["High"], bars["Low"] = bars[["Open", "Close"]].max(axis=1), bars[["Open", "Close"]].min(axis=1)
bars.to_csv("bars.csv")
dates = at[report.ravel() == 1].to_frame(index=False)
dates.assign(Type=7, Value=1, Time="before_open").to_csv("earnings.csv", index=False)
```

`earnings.csv` has a line for each date: `Date,Symbol,Type,Value,Time`. `Type` is a number you choose, `Value` anything but 0, `Time`
is `before_open`, `after_close` or a clock time such as `16:30`. The script names both files and the event:

```rts
// earnings.rts
Import:
    DataSource: CSV
    CSVFile: bars.csv
    CSVFields: Date, Symbol, Open, Close, Volume, High, Low
    EventListFile: earnings.csv
Data:
    Earnings: Event(7) > 0
Strategy: AfterEarnings
    Side: Long
    QtyType: Percent
    Quantity: 5
    EntrySetup: Earnings
    ExitRule: BarsHeld >= 5
```

```bash
photontest signal earnings.rts --item Earnings --output earnings_report
```

What you see:

```text
                                                          1 bar  5 bars  20 bars
  minus other symbols on the day without an event nearby  0.09%   0.52%    0.57%
    days compared                                           105      61       61

                 before 5  before 3  before 1  day 0  after 1  after 2  after 3  after 5  after 10  after 15  after 20
  difference        0.11%     0.06%     0.03%  3.03%    0.08%    0.21%    0.32%    0.54%     0.54%     0.60%     0.57%
```

- **Day 0** is the first day the price could react. An event `after_close` counts on the next trading day. Without a `Time` the
  date counts as written, and the report says "timing not verified".
- **The comparison** is with other stocks on the same day that have no event of their own nearby: in the days of a column, the
  wait for the entry included, or the 5 on either side. In an earnings season most of the others report too, and their own jumps
  would turn your rise into a fall.
- **Days compared:** a day on which every other stock has an event nearby is left out. The longer the column, the fewer days
  remain. More stocks help, best some that report in other weeks. With one stock, its own days far from an event are used.
- **Many events on one day** are averaged and count as one day. Later days that overlap widen the error.
- **The table** starts at the price your strategy would get, the next open here. Day 0 is over by then: the 3% is what you missed.
- **A date from the prices themselves,** such as a gap or a new low, belongs in the formula, not in the file:
  `EntrySetup: O > 1.03 * C[1]`. Every other stock then stays in the comparison, as for any price rule.
- **An event with a price rule,** such as `Earnings and C > MA(C, 50)`, is compared in the same way as the event alone.

## What the import does not do

- It does not decode `.rtd` files or fetch data from data providers. Give
  it a CSV `Import` or a `DataFile` that names a local CSV or Parquet file.
- It does not run scans, optimizations, Orders generation or report
  windows.
- A successful import is not a claim that the numbers equal those of any other tool.
