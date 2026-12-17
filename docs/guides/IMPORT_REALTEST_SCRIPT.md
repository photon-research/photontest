# Import a RealTest script

This guide takes one RealTest `.rts` script from audit to a finished PhotonTest
run, using the normal importer. It shows what the importer refuses and why, which
engine options it sets, and how to run the result.

It needs only the installed package. RealTest itself is not needed; to compare the
result with native RealTest, continue with
[Compare against native RealTest](COMPARE_WITH_NATIVE_REALTEST.md).

PhotonTest imports a bounded subset of RealTest. It is not a drop-in replacement;
see [`LIMITATIONS.md`](../LIMITATIONS.md) and the
[RealTest compatibility reference](../reference/REALTEST_COMPATIBILITY.md).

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

The same two files also run unchanged in native RealTest. PhotonTest reads the CSV
named by the `Import` section; it does not read RealTest's `.rtd` files.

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

- `DaysHeld` is a parse error in native RealTest 2.0.99.22, so the importer refuses
  it too.
- `RandomSeed` is refused because RealTest's random-number sequence has not been
  reproduced.

Refusals include syntax that native RealTest itself rejects, settings and forms
whose native behaviour is not yet settled or reproduced, and unknown settings.
The compatibility reference lists each refused form with its reason. Recognized
native settings with no PhotonTest effect are accepted with an explicit "ignored"
note, including output/workflow settings (`Save...`, `Orders...`, scan and optimize
settings). This policy applies only to known settings; unknown, native-invalid or
unsettled names still refuse. PhotonTest produces its own results and does not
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
| `qty_round_step` | `1.0` | Whole shares, RealTest's default when `QtyRound` is absent. |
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
result = pt.run_backtest_advanced_fast(
    strategies, data, initial_capital=config.initial_capital, options=config.engine_options,
)
print(pt.summary(result))
print(pt.trades_frame(result)[["symbol", "entry_date", "exit_date", "shares", "pnl"]].head())
```

`load_ohlcv_csv` reads a RealTest-style CSV (`Date`, `Symbol`, `Open`, ...) into
PhotonTest's data shape. Pass `config.engine_options` unchanged: they are what make
the run follow the script. Reading the result is covered in the
[quick start](QUICK_START.md#4-reading-the-results).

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

### Trial log and sealed holdout (PhotonTest extension)

Off by default. With none of these options a run writes nothing and reports
exactly what it did before.

- `--trial-log PATH` (`run_rts(..., trial_log=PATH)`, `-test` and `-optimize`)
  counts the run in a trial registry (a SQLite file) and prints the honest trial
  count and the deflated Sharpe ratio (DSR). Runs of one script share a family:
  the script with every number set to 0, on the same data. Editing a number,
  a script sweep, `-test` and `-optimize` therefore count together; a structural
  edit starts a new family. Each configuration counts once. An `-optimize` run
  counts every trial (its default configuration is the one `-test` runs). A run
  that fails after the script checks still counts.
- Each finished configuration logs one per-period (daily) Sharpe. The DSR deflates
  this run's daily returns (an `-optimize` run's best trial) against those
  Sharpes, with N = the family's trial count. With fewer than 2 logged Sharpes,
  or Sharpes for fewer than half the family's trials (script sweeps count but log
  no Sharpe), the DSR is reported as insufficient evidence instead of a number.
- `--holdout-start DATE` ends the loaded data the bar before DATE, before
  anything is prepared or run (also for data a sweep shares). The test window
  reads only those bars too: `EndDate: Latest`, `NumBars` and the `?StartDate`
  and `?EndDate` they set come from the last bar before DATE, as on a file cut
  there, so bars after DATE change nothing before it. Import `RemoveLatest`
  drops the last day before DATE. `--open-holdout
  "reason"` runs the full range once and records the opening in the trial log; a
  second opening of the same script and DATE is refused unless `--reopen` is
  given, and that opening is recorded too. An opened run is a look, not a new
  trial: it reports the family without adding to it. A Parent (daily) timeframe
  source cannot be clipped yet, so a holdout refuses it.
- `--json` adds `trial_log`: `registry_key`, `n_trials`, `n_sharpes`, `sharpe`,
  `dsr`, `dsr_status` (`ok` or `insufficient_evidence`), `holdout_start`,
  `holdout_opened`.

## What the import does not do

- It does not decode `.rtd` files or fetch data from RealTest data providers. Give
  it a CSV `Import` or a `DataFile` that names a local CSV or Parquet file.
- It does not run scans, optimizations, Orders generation or RealTest's report
  windows.
- A successful import is not a claim that the numbers equal native RealTest. Check
  that with [Compare against native RealTest](COMPARE_WITH_NATIVE_REALTEST.md).
