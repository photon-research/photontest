# Columns from your own code and from Learn

Status: `Column(...)` and `Learn(...)` work in backtests in this release, on the Python and Rust cores. Live and
paper trading run both on the daily base clock ([section 21](#21-live-and-paper-trading)).

A script already reads named columns: one number per date and per symbol, such as `MomRank: #Rank Momentum`.
Most columns are formulas. This guide covers two other ways to make one:

- **`Column(...)`** lets a function you write in Python, or in Rust, make a column (sections 1 to 10).
- **`Learn(...)`** trains a model on your own formulas, step by step through time, and makes a column of its
  forecasts (sections 11 to 20).

PhotonTest makes both before the bar loop and hands the finished columns to the engine. From then on they are
columns like any other: strategies, other Data items and formulas read them by name. The engine, the Rust core,
fills, costs and accounting do not change. A script without `Column(...)` or `Learn(...)` runs exactly as before.

Use `Column(...)` when a formula is awkward or slow to write: a score across symbols with your own rules, a
statistic from a library, or a signal you already have in Python. Use `Learn(...)` when you want to know whether a
set of formulas forecasts later returns or volatility, and to trade on that forecast.

## The example files

The examples are in the source checkout under `examples/columns/`. They are not part of the installed package.

| File | What it is |
|---|---|
| `make_demo_data.py` | writes `columns_demo.csv`: made-up daily bars for six symbols |
| `demo_columns/` | a Python package with two column functions |
| `demo_columns_rs/` | the momentum column again, computed in Rust (PyO3) |
| `momentum.rts` | a small book that reads the Python column |
| `momentum_rust.rts` | the same book reading the Rust column; it makes the same trades |
| `channel.rts` | two outputs of one function, a Parameters value and a formula over a column |
| `learn_forecast.rts` | three `Learn` forecasts (return, rank and volatility) from formulas and a column |
| `learn_yes_no.rts` | a yes/no `Learn` forecast; it needs no outside code |
| `learn_barrier.rts` | a `Barrier` target learned only on the bars where a setup holds (`rows`) |
| `learn_barrier_short.rts` | a short `Barrier` whose levels scale with volatility (`ATR`) |
| `learn_filter.rts` | one setup three ways: alone, filtered by a `Learn` and sized by it, for `photontest learn compare` |
| `learn_meta.rts` | a `Learn` of whether a setup's own past trades made money (`TradeWon`), and the setup filtered by it |
| `learn_auto.rts` | a `Learn` that picks its model and settings in each training window (`budget = normal`) |

The books are teaching examples on made-up data, not recommended strategies.

## 1. Write a column function

<!-- file: examples/columns/demo_columns/demo_columns/features.py -->
```python
import photontest as pt


@pt.column(outputs="z", warmup=lambda lookback=60: lookback)
def momentum_z(bars, lookback=60):
    """How far each symbol's return over `lookback` bars is above the day's average, in standard deviations."""
    ret = bars.C / bars.C.shift(lookback) - 1
    return ret.sub(ret.mean(axis=1), axis=0).div(ret.std(axis=1), axis=0)


@pt.column(outputs=["pos", "width"], warmup=lambda length=20: length)
def channel(bars, length=20):
    """Where the close sits in its `length`-bar high-low channel (0 = low, 1 = high), and the channel's width."""
    high = bars.H.rolling(length).max()
    low = bars.L.rolling(length).min()
    return {"pos": (bars.C - low) / (high - low), "width": (high - low) / bars.C}
```

What each part means:

- **`@pt.column(outputs, warmup)`** marks the function as a column. PhotonTest runs only functions that carry
  this marker. The marker does not change the function: you can still call it yourself in a notebook.
- **`outputs`** names what the function returns: one name, or a list of names.
- **`warmup`** is how many of each symbol's own bars, at the start of its history, cannot have a value yet. It is
  a number, or a small function of the parameters, as here: the warm-up of `momentum_z` is its `lookback`.
- **`bars`** holds the prices. `bars.O`, `bars.H`, `bars.L`, `bars.C` and `bars.V` are pandas DataFrames with one
  row per date and one column per symbol. They show only the symbols that have a bar by the test end date. A date
  on which a symbol has no bar is missing (NaN). Reading `bars.V` when the data has no volume stops the run with a
  clear message. Do not change these tables.
- **Parameters** come from the script as keyword arguments. Give each one a default.
- **The result** is a dict from each output name to a DataFrame with the same dates and symbols. A function with
  one output may return the DataFrame itself, as `momentum_z` does.

Three more settings of `@pt.column`, all optional:

- **`inputs=("Earn", ...)`** names extra columns of the loaded data (beside O, H, L, C and V) that the function
  reads, as `bars["Earn"]` (a DataFrame like `bars.C`). Only declared names are visible; a declared name the data
  does not have stops the run with a message that names it. Inputs come from the data file or `extra_matrices`;
  Data items and Library formulas are made later and cannot be inputs, and an input that another column or
  feature provider of the run makes is refused by name. The look-ahead checks cut and change inputs
  like prices. An input may also be a dated series that is not a symbol, such as a volatility index or a
  rate, read as `bars["VIX"]` ([Dated series](#dated-series-that-are-not-symbols)).
- **`warmup={"fast": 20, "slow": 120}`** gives one warm-up per output, so a short output is not held back by a long
  one. A warm-up function may return such a dict too.
- **`full_history=True`** (or a list of outputs) says an output reads its history from the start on purpose, for
  example a drawdown from the highest value ever. The short-history check skips those outputs only; see
  [section 6](#6-look-ahead-checks).

Three rules keep a column honest. PhotonTest checks the first two (see [section 6](#6-look-ahead-checks)).

1. Use only rows up to the current one. `shift(n)` with a positive `n`, `rolling(...)` and statistics across
   symbols on one date are fine. `shift(-1)`, `bfill()` and statistics over the whole history read the future.
2. Do not depend on where the history starts. For example, do not divide by each symbol's first price.
3. Give the same answer every time: no unseeded random numbers, no clock, no file that changes.

## 2. Make PhotonTest trust it

PhotonTest runs column code only from modules you have said you trust. A script can name a function. It can
never make code trusted. There are two ways to trust a module, and a third for MCP agents.

**Install a package that offers it.** The package's `pyproject.toml` lists its columns in the
`photontest.columns` entry-point group:

<!-- file: examples/columns/demo_columns/pyproject.toml -->
```toml
[project.entry-points."photontest.columns"]
momentum_z = "demo_columns.features:momentum_z"
channel = "demo_columns.features:channel"
```

Install it into the environment that has PhotonTest. With `-e` (editable), changes to the code take effect
without installing again:

```bash
pip install -e examples/columns/demo_columns
```

**Or list the module in an environment variable.** `PHOTONTEST_TRUSTED_COLUMN_MODULES` takes module names,
separated by commas. List each module by its full name. The module must still be importable: installed, or in a
folder on `PYTHONPATH`. PhotonTest does not add the script's folder to the import path.

```bash
export PHOTONTEST_TRUSTED_COLUMN_MODULES=demo_columns.features
export PYTHONPATH=$PWD/examples/columns/demo_columns
```

Either way, the function must also carry the `@pt.column` marker. Trust is checked before anything is imported.
PhotonDesk and the MCP server read the variable when they start, so set it before you start them.

**Or let an MCP agent write modules into one folder.** Start the MCP server with `--python-dir PATH`. The agent then
writes modules with the MCP tool `write_column_module` into `PATH/agent_columns/` and a script names them as
`Column("agent_columns.<name>:<function>", ...)`. The server trusts the plain files directly in that folder, and only
in its own process; a link, a file elsewhere, a script or a config is never trusted, and without the option such a
`Column(...)` is refused with a message that names `--python-dir`. A rewritten module takes effect at the next run.
Look-ahead checks work as for any column. Live and paper trading never read `--python-dir`: there a module is
trusted only in the two ways above. This is trusted local code that runs with your rights, not a sandbox. Details:
[the agent guide](../agent/AGENTS.md#python-columns-written-by-the-agent---python-dir-off-by-default).

## 3. Use it in a script

<!-- file: examples/columns/momentum.rts -->
```rts
// momentum.rts: a Python column in a script. Guide: docs/guides/COLUMNS_AND_LEARN.md

Settings:
    DataFile: columns_demo.csv
    StartDate: Earliest
    EndDate: Latest
    BarSize: Daily

Data:
    MomZ: Column("demo_columns.features:momentum_z", lookback = 60)

Strategy: Leaders
    Side: Long
    EntrySetup: MomZ > 1 and C > MA(C, 50)
    ExitRule: MomZ < 0
    SetupScore: MomZ
    MaxPositions: 2
    QtyType: Percent
    Quantity: 45
```

The line `MomZ: Column("demo_columns.features:momentum_z", lookback = 60)` says: make a column named `MomZ` with
the function `momentum_z` from the module `demo_columns.features`, called with `lookback=60`. The strategy then
reads `MomZ` like any other column.

Run it from the examples folder:

```bash
cd examples/columns
python make_demo_data.py
photontest -check momentum.rts
photontest -test momentum.rts
photontest -test momentum.rts --core rust_only
```

`-check` reads the script without importing or running your code. A mistake inside the function shows up only
when you run the test. Both cores give the same trades: the column is computed in Python before the bar loop and
handed to whichever core runs the bars.

## 4. `Column(...)` in detail

```text
Name: Column("module:function", out = "output", key = value, ...)
```

- `Column(...)` must be a whole Data item. It is refused inside a formula and in any other section.
- The first value, in quotes, is the module and the function, joined by a colon.
- `out = "..."` picks one output when the function has several. You can leave it out when it has one.
- `causal_check = "on"` turns the look-ahead checks on for this column in a backtest ([section 6](#6-look-ahead-checks));
  in backtests they are off by default. `causal_check = "off"` keeps them off explicitly (refused in live and paper).
- Every other keyword goes to the function. A value is a number, a quoted string, `True` or `False`, a list such
  as `[5, 10]`, or the name of a Parameters item. A Parameters name lets `-optimize` try several values.
- `out` and `causal_check` are never passed to the function. A keyword the function does not take is an error.
- Inside `Column(...)`, `=` sets a keyword. Everywhere else in a script, `=` still means "equals".

The item's name is the column's name. It uses letters, digits, dots and underscores and starts with a letter
or underscore. It must not clash with another Data, Library or Parameters name. It must not look like a
built-in: a price, calendar or indicator name (`C`, `Day`, `MA20`), a position or portfolio name, or a name
that formulas read in a special way because of how it starts (`S.`, `T.`, `SD`, `Info`, `_rt_`). It must not
start with a clock word (`Daily`, `Weekly`, `Monthly`, `Quarterly`, `Yearly`, `Hourly`), because such a name
moves an item to another clock. The message says which rule a name breaks.

One function can feed several columns. `channel.rts` reads both outputs of `channel`, takes the channel length
from Parameters and uses an ordinary formula over a column:

<!-- file: examples/columns/channel.rts -->
```rts
// channel.rts: two outputs of one column, a Parameters value and formulas over a column.
// Guide: docs/guides/COLUMNS_AND_LEARN.md

Settings:
    DataFile: columns_demo.csv
    StartDate: Earliest
    EndDate: Latest
    BarSize: Daily

Parameters:
    Len: 20

Data:
    Pos: Column("demo_columns.features:channel", out = "pos", length = Len)
    Width: Column("demo_columns.features:channel", out = "width", length = Len)
    Calm: Width < MA(Width, 50)

Strategy: ChannelDip
    Side: Long
    EntrySetup: Pos < 0.1 and Calm
    ExitRule: Pos > 0.6 or BarsHeld >= 10
    SetupScore: 1 - Pos
    MaxPositions: 3
    QtyType: Percent
    Quantity: 30
```

Two `Column(...)` items that name one function with the same parameters share one call, so `channel` runs once here.

## 5. Warm-up, dates and labels

- **Warm-up and gaps.** The column is missing before each symbol's first bar, on any date the symbol has no bar,
  and for its first `warmup` bars, even if the function returned a number there. A symbol that starts late gets its own warm-up. A missing value follows the
  normal rule: a condition that reads it is false.
- **The test start does not move.** A column never delays the first bar of any strategy. If you need the column
  ready on the first test day, load more history before `StartDate`.
- **Known at the close.** A column's value on a bar may use that bar's close, so it counts as known only at the
  close, like `C`. A formula that runs at the bar's open or inside it cannot read it on that bar: an entry at the
  same bar's open, a fill-bar quantity, or an open or intrabar `Slippage`, `OpenSlip`, `LimitSlip` or `StopSlip` is
  refused as look-ahead. Read the column at `[1]` there.
- **The test end date.** The function sees bars only up to the test end date. Later rows are missing in the
  column. A symbol whose first bar comes after the test end is not in `bars`, and its column is missing.
- **Orders runs.** `-orders` adds one made-up bar after the last real bar to place the next orders. A column
  stops at the last real bar: its value on the made-up bar is missing.
- **Labels.** Before it uses a result, PhotonTest matches its rows and columns to the data by label, not by
  position, so their order does not matter. Dates are compared in the data's own time zone.
  - A date or symbol that is not in `bars` is an error.
  - A date or symbol that appears twice is an error.
  - A date or symbol that is left out becomes missing values. Dropping empty rows is fine.

### Dated series that are not symbols

Some inputs are one number per date, not per symbol: a volatility index, a spread between futures, an interest
rate, an exchange rate. Such a series often has more history than the symbols you trade. Declare it like any input
and say where it is in the run's `series` option:

```text
@pt.column(outputs="v", inputs=("VIX",))
def calm(bars):
    vix = bars["VIX"].reindex(bars.C.index)          # the series on the bar dates
    return pd.DataFrame({s: (vix < 20).astype(float) for s in bars.C.columns})

options = {"core": "rust_only", "feature_providers": [...],
           "series": {"VIX": {"path": "vix.parquet"}}}  # or {"values": a pandas Series} in Python
```

- **What the function sees.** `bars["VIX"]` is a pandas Series, not a dates x symbols table: first the series' own
  rows before the first bar (any length), then one value per bar row, on the bar dates. Use the whole Series for
  rolling statistics that need more history than the bars have; `.reindex(bars.C.index)` gives the bar rows only.
- **The file.** Parquet, or CSV by its suffix, with the columns `date`, `value` and an optional `asof`: the UTC time
  the value was taken. A date may have several rows, for example a value taken just before the close and the final
  value later. The newest one taken by the open that the date's bar row was last decided for counts (`at: close`: the
  next session's open, `at: open`: that day's open; sessions of the run option `calendar`, New York's without one), so
  a value revised later never changes a past row; if none was taken by then, the first one counts.
  `pt.write_series_value(path, date, value, asof=None)` adds one row safely (a temporary file, then a rename) and
  stamps it now when `asof` is left out. Your data job writes the file; PhotonTest never fetches a series.
- **`at: close`** (the default): a value dated d is known at the close of d and sits on the row of d.
- **`at: open`**: a value dated d is known before the open of d (for example a futures move measured that
  morning). It sits on the row before d, whose open target trades at that open. Only a weights book
  ([weight books](WEIGHT_BOOKS.md)) can read it, and only in a part whose targets trade at that open (the
  `day` slot): a plain column's values count as known at the close, so it is refused.
- **`stale: last`** (the default): a date with no value, or a NaN, takes the last value before it. **`stale:
  missing`**: only a value dated since the previous row counts; otherwise the row is missing, so a rule that
  needs a fresh value makes no new entry.
- **Calendars.** Rows are matched by date. A series on another calendar (futures, currencies) fits: each row takes
  the newest value on or before its date.
- Refused by name: a name that is both a data column and a series, a file that does not read, a key other than
  `path`, `values`, `at` and `stale`, the names `O`, `H`, `L`, `C` and `V`, and intraday bars (several rows per
  day: a daily value is not known on a day's early bars).
- **Scripts.** An RTS script's `Column(...)` reads a series only when the run options name it (Python, a live
  config). There is no `Settings:` line for series yet; it will come if users ask for one.

## 6. Look-ahead checks

A column that peeks at later bars makes a backtest look better than it could ever trade. PhotonTest can test a
column before the run uses it by running the function again on changed history and comparing the values:

- **Cut test.** History is cut at three dates: the middle, near the end, and the second-to-last bar. Where the
  values do not change at one of them, it is also cut at the last bar before it where they do, so a part that trades at
  month ends is tested at some. Every value
  up to and including each cut date must match the full run.
- **Future-change test.** After a date, prices are changed and some later bars are removed. Every value up to that
  date must match.
- **Short-history test.** The function sees only the last part of history: the warm-up and a little more. The
  last values must match. This catches a column that depends on where its history starts.

Values match when they agree to about nine significant digits. The short-history test asks for about six, because
rolling statistics round a little differently when history starts later. Two missing values match.

In **backtests**, look-ahead checks are **off by default** so ordinary runs do not recompute a column four to five
times. Turn them on for a column with `causal_check = "on"` (RTS: `Column(..., causal_check = "on")`; Python:
`pt.Column(..., causal_check="on")` or `pt.weights(..., causal_check="on")`), or for every column and weights book of a
run with the run option `check_columns: True` (a `causal_check` on an item wins). Learn audits check columns by default.
In live and paper trading the checks are always on. Activation refuses an explicit `causal_check = "off"`
([section 21](#21-live-and-paper-trading)). One test runs in a backtest by default: the open-time test (below) of a
weights book that reads an `at: open` series (three more runs of the book; `causal_check = "off"` skips it).

When enabled, a failure stops the backtest. The message names the column, the test, the symbol and the first date
that changed, and says what to try: fix the column, raise `warmup`, or set `causal_check = "off"`. If the history is
too short to run the checks, the run stops and says how many bars it needs.

A function with several outputs is computed once per run for each set of parameters, however many `Column(...)`
items read its outputs, and its checks rerun it once per changed history, comparing every output read by a checked
`Column(...)` item (each past its own warm-up; an output no checked item reads is not compared). A weights tree
([reference](../reference/WEIGHT_BOOKS_REFERENCE.md#5-checks)) compares all its outputs, its node outputs included. An output declared
`full_history` skips only the short-history test; the cut and future-change tests still run on it.
When the check is on, the run's notes name each such column: `the short-history look-ahead check is skipped for
script columns 'Drawdown' (they read history from the start on purpose: full_history)`.

A pass is remembered until PhotonTest exits. It holds for the same column file, the same parameters (defaults
included), the same settings and the same data. If you edit the column's file while PhotonTest runs, the new code
runs only after you reload the module or restart PhotonTest. The checks run the function about five more times,
so a checked run of a column takes longer. `-optimize` and walk-forward runs check each new parameter set and
each new end date again.

Setting `causal_check = "off"` explicitly keeps the checks off and adds an info note to the run's result:
`look-ahead checks are off for script columns 'MomZ' (causal_check = "off")`. `-test`, `-optimize` and `-orders`
print it as an `info:` line, `--json` lists it under `notes`, and so does the MCP tool `run_rts_script`. Live and
paper activation refuses `causal_check = "off"`.

**Series.** A series input ([Dated series](#dated-series-that-are-not-symbols)) is cut and changed with the bars in
the cut and future-change tests. The short-history test shortens the bars only and keeps the series' own rows before
them, because live trading loads a short window of bars but reads the whole series file. A window over a series on
another calendar than the bars' can fail it: live would compute it differently from a long backtest. One more test runs for
an `at: open` series: its value on one row (the first from the middle on whose open targets trade) is made missing,
then far above and far below every value (so a threshold rule sees it change), and only that row's open targets
(outputs whose name ends in `_open`) may change. A part whose targets trade at the close, or an event overlay that
carries the value into one, fails it with `(open-time test)`. The common scale of `t.interval_cap` is such an
overlay: use `separate=True` in a book that reads an `at: open` series.

What the checks cannot see:

- Code that reads the clock, or a file or web service that changes over time.
- Changes in other modules that your column's module imports, or a rebuilt Rust library. A remembered pass
  follows only the column's own module file, so restart PhotonTest (or PhotonDesk, or the MCP server) after such
  a change.
- A peek that happens only on some dates, for example only on Fridays or at month ends. The checks look at a few
  dates only, so such a column can pass.
- Whether the column is right. A pass means the values did not change on these tests, nothing more.

## 7. A column in Rust

A compiled function cannot carry the `@pt.column` marker. So the Rust example keeps a thin Python wrapper that
does: it hands the close prices to Rust as a NumPy array and puts the dates and symbols back on the result.

<!-- file: examples/columns/demo_columns_rs/python/demo_columns_rs/__init__.py -->
```python
@pt.column(outputs="z", warmup=lambda lookback=60: lookback)
def momentum_z(bars, lookback=60):
    """Same as demo_columns.features:momentum_z, computed in Rust."""
    close = bars.C
    values = _momentum_z(close.to_numpy(dtype="float64"), int(lookback))
    return pd.DataFrame(values, index=close.index, columns=close.columns)
```

The crate in `examples/columns/demo_columns_rs/` has:

- `Cargo.toml` and `src/lib.rs`: the Rust function, built with PyO3 as the module `demo_columns_rs._native`;
- `python/demo_columns_rs/__init__.py`: the wrapper above;
- `pyproject.toml`: the build settings and the `photontest.columns` entry point;
- `.gitignore`: keeps the `target/` build folder out of git.

Build and install it with pip. You need a Rust toolchain (from [rustup.rs](https://rustup.rs)). The first build
downloads its build tool (maturin) and the Rust libraries it uses.

```bash
pip install examples/columns/demo_columns_rs
cd examples/columns
photontest -test momentum_rust.rts
```

`momentum_rust.rts` is the same book as `momentum.rts`. Only its Data line differs, and it makes the same trades:

<!-- file: examples/columns/momentum_rust.rts -->
```rts
// momentum_rust.rts: the same book with the column computed in Rust. Guide: docs/guides/COLUMNS_AND_LEARN.md

Settings:
    DataFile: columns_demo.csv
    StartDate: Earliest
    EndDate: Latest
    BarSize: Daily

Data:
    MomZ: Column("demo_columns_rs:momentum_z", lookback = 60)

Strategy: Leaders
    Side: Long
    EntrySetup: MomZ > 1 and C > MA(C, 50)
    ExitRule: MomZ < 0
    SetupScore: MomZ
    MaxPositions: 2
    QtyType: Percent
    Quantity: 45
```

After you change the Rust code, install again and restart PhotonDesk or the MCP server if they are running.

## 8. From Python

In the Python API, `pt.Column(...)` makes the same column. Pass it in `options["feature_providers"]`, and give
it the name the strategy reads with `alias`:

```python
import pandas as pd
import photontest as pt

bars = pd.read_csv("columns_demo.csv", parse_dates=["Date"])
data = (bars.rename(columns={"Date": "date", "Symbol": "symbol", "Open": "O", "High": "H", "Low": "L",
                             "Close": "C", "Volume": "V"})
        .set_index(["date", "symbol"]).sort_index())
strategy = pt.AdvancedStrategy(
    name="Leaders", side="long",
    entry_setup="MomZ > 1 and C > MA(C, 50)", exit_rule="MomZ < 0", setup_score="MomZ",
    max_positions=2, qty_type="percent", quantity=0.45,
)
mom_z = pt.Column("demo_columns.features:momentum_z", alias="MomZ", lookback=60)
result = pt.run_backtest(strategy, data, options={"feature_providers": [mom_z]})
print(pt.summary(result))
```

The same trust rule applies: the module must be installed with an entry point or listed in
`PHOTONTEST_TRUSTED_COLUMN_MODULES`.

A script run from Python can also get `feature_providers` as an engine option override, for example
`run_rts(path, engine_options={"feature_providers": [...]})`. They are added after the script's own columns. An
empty value (`None` or `""`) keeps the script's columns. MCP tools do not accept this option.

## 9. What this release refuses

Each refusal is a clear message that names the column.

- **Live and paper trading.** Activation refuses a `Column(...)` item with `causal_check = "off"`, and one that
  reads a provider that runs only in backtests ([section 21](#21-live-and-paper-trading)).
- **Other clocks.** A `Column(...)` item below a `BarSize` line that differs from the test's own, below a
  `Session` line, or with a clock word at the start of its name.
- **Clocked Data items.** In a script whose Data section uses clocks (a `BarSize` or `Session` line, a
  `DataValueFile`, or a name such as `WeeklyClose`), other Data items cannot read a column yet. Read it in the
  strategy instead.
- **Strategies on another clock.** A strategy whose own `BarSize` differs from the test's (for example `Weekly`
  in a daily test) cannot read a column. A strategy whose `BarSize` is the test's own can.
- **`-scan`.** A script with a column cannot run as a scan.
- **`Column(` anywhere but a whole Data item.**

On the Rust core, the column itself is always computed in Python. A script with columns may also use a SymInfo
file and still run on Rust. When every feature provider is a script column, as in a script, a column's own error
(from its function, its returned table or its look-ahead checks) stops the Rust run with the same message as on
Python. The run does not fall back to Python to repeat it. A few setups still run on the Python core; see
[LIMITATIONS.md](../LIMITATIONS.md#script-columns-column).

## 10. Main messages

Each message names the column in quotes, for example `Column 'MomZ': ...`. The table shows the key words of
each message.

| The message says | Why | What to do |
|---|---|---|
| `module 'demo_columns.features' is not trusted` | The module is neither offered by an installed package nor listed in `PHOTONTEST_TRUSTED_COLUMN_MODULES`. | Install the package, or list the module ([section 2](#2-make-photontest-trust-it)). |
| `is not marked with @pt.column` | The function has no marker. | Add `@pt.column(...)` above it. |
| `declares 2 outputs (pos, width); choose one with out` | The function returns more than one output. | Add `out = "..."`. |
| `has no output 'x'; it declares` | `out` names an output the function does not declare. | Use one of the names listed. |
| `does not take these parameters` | A keyword the function does not take. | Fix the spelling, or add the parameter. |
| `the returned table has date ...` or `symbol ...` with `that is not in the bars` or `more than once` | The result's labels do not fit the data. | Return tables indexed by the dates and symbols in `bars`. |
| `the column reads bars.V, but the data has no volume` | The function read volume, and the data has none. | Use data with volume, or do not read `bars.V`. |
| `look-ahead check failed` with `(cut test)`, `(future-change test)` or `(short-history test)` | The column changed its past values ([section 6](#6-look-ahead-checks)). | Fix the function, raise `warmup`, or set `causal_check = "off"`. |
| `look-ahead check failed (open-time test)` | A value known only before the next open reaches a target decided at a close. | Read the `at: open` series only in the `day` slot, and give `interval_cap` `separate=True`. |
| `series 'X': cannot read ...` or `is both a data column and a series` | The series file is missing or unreadable, or its name is taken. | Fix the path, or rename one of the two. |
| `is known before the open (at: open), so only a weights book's open targets may read it` | A plain column declares an `at: open` series. | Read it in a weights book's `day` slot. |
| `the look-ahead check needs at least ... bars` | Too little history to run the checks. | Load more history, or set `causal_check = "off"`. |
| `runs on the test bar size only` | The item is on another clock ([section 9](#9-what-this-release-refuses)). | Move it above `BarSize` and `Session`, or rename it. |
| `runs on its own ... clock and reads Column` | A strategy on another clock reads the column. | Read it in a strategy on the test's own clock. |
| `runs on its own clock and reads script column` | The same, from the Python API. | Read it in a strategy on the test's own bar size. |
| `are prepared before columns exist` | Another Data item reads the column, in a Data section that uses clocks. | Read the column in the strategy instead. |
| `must be a whole Data item` | `Column(` inside a formula or another section. | Give it its own Data item and use that name. |
| `not available in -scan` | Scans do not compute columns. | Run it with `-test`. |
| `live and paper trading refuse that` | A live or paper deployment has a column with `causal_check = "off"`. | Remove `causal_check = "off"` ([section 21](#21-live-and-paper-trading)). |

## 11. Learn: a forecast as a column

`Learn(...)` trains a model on formulas you choose (the features) to forecast what happens next (the target). It
trains step by step through time: each model learns only from outcomes that were already known on the day it was
trained, and forecasts the bars after that day. The forecasts become a column that the strategy reads by name.

<!-- file: examples/columns/learn_forecast.rts -->
```rts
// learn_forecast.rts: three Learn forecasts from formulas and a column, read by a strategy.
// Guide: docs/guides/COLUMNS_AND_LEARN.md

Settings:
    DataFile: columns_demo.csv
    StartDate: Earliest
    EndDate: Latest
    BarSize: Daily

Data:
    IBS: (C - L) / (H - L)
    MomZ: Column("demo_columns.features:momentum_z", lookback = 60)
    Pred: Learn(target = FwdRet(5), features = [IBS, RSI(C, 2), ROC(C, 5), MomZ], model = ridge, window = 250)
    Best: Learn(target = #PercentRank FwdRet(5), features = [IBS, RSI(C, 2), MomZ], model = ridge, window = 250)
    Risk: Learn(target = FwdVol(20), features = [ATR(14) / C, StdDev(ROC(C, 1), 20)], model = ridge, window = 250)
    Size: Min(30, 0.2 / Risk)

Strategy: Leaders
    Side: Long
    EntrySetup: Pred > 0 and C > MA(C, 50)
    ExitRule: Pred < 0
    SetupScore: Best
    MaxPositions: 3
    QtyType: Percent
    Quantity: Size
```

What each `Learn` line says:

- **`Pred`** forecasts `FwdRet(5)`: the return from the next open to the open five bars after it. It learns from
  four features: two formulas written in the line, the Data item `IBS` and the column `MomZ`. A feature can be any
  formula a Data item could be, within the rules of [section 17](#17-what-this-release-refuses-for-learn).
- **`Best`** forecasts where each symbol's `FwdRet(5)` will rank among the symbols, from 0 (worst) to 100 (best).
- **`Risk`** forecasts `FwdVol(20)`: the daily volatility of the next 20 bars (0.02 means 2% a day). The Data item
  `Size` reads it, so a stock with 2% daily volatility gets 10% of equity and one with 4% gets 5%, at most 30%.
- **`model = ridge`** is ridge regression, built into PhotonTest. The default model is `trees`, which needs an
  optional install ([section 14](#14-settings-defaults-and-the-pinned-line)).
- **`window = 250`** trains each model on the last 250 bars. The demo data is only 750 bars long, and the default
  window would wait three years for its first forecast.

The strategy reads the forecasts as written. `Pred` can be zero or negative, and `ExitRule: Pred < 0` exits when it
is. A missing forecast follows the normal rule: a condition that reads it is false, so it never starts an action by
itself. Before the first forecast, `Pred` is missing and the strategy does not trade.

A forecast on a bar may use that bar's close, so, like a column, it is known only at the close
([section 5](#5-warm-up-dates-and-labels)). The default market order decides at the close and fills at the next
open, so it can read `Pred`. An entry at the same bar's open, or an open or intrabar `Slippage`, that reads `Pred`
is refused as look-ahead; read `Pred[1]` there.

The order of work in a run: `Column` outputs first, then the formulas the features read, then the `Learn` models,
then the Data items that read a `Learn` (here `Size`), then the strategies.

Run it from the examples folder, as in [section 3](#3-use-it-in-a-script) (the column needs the trust setting of
[section 2](#2-make-photontest-trust-it)):

```bash
photontest -check learn_forecast.rts
photontest -test learn_forecast.rts
photontest -test learn_forecast.rts --core rust_only
```

`-check` never trains a model and never imports LightGBM. `-test` prints the usual results and then a report for
each `Learn` item. For `Pred` it starts like this:

```text
Learn Pred: Learn(target = FwdRet(5), features = [IBS, RSI(C, 2), ROC(C, 5), MomZ], model = ridge, retrain = Monthly, window = 250, pool = all, seed = 1)
  label (return): O[t+6] / O[t+1] - 1, known at the open of bar t+6
  learner ridge (numpy 2.2.6); fits 23, first forecast 2021-01-04, last cutoff 2022-11-01
  skill: rank correlation -0.06492 (se 0.02864) over 481 dates; baselines: best single feature -0.09498 (model -0.06492 on the same rows)
```

The demo prices are random, so there is nothing to learn. The skill is near zero or below, and any profit is luck.
"No edge found" is a normal result. [Section 15](#15-the-report) explains each line. Both cores make the same
trades: the forecasts are computed once, in Python, and handed to whichever core runs the bars.

## 12. Targets

A target says what to forecast. It may use only the forms below. These forward names read later bars, so they
are allowed only as a `Learn` target. Anywhere else in a script they are an error that says so.

For a forecast on bar `t`:

| Target | The value it learns | Known at | The forecast |
|---|---|---|---|
| `FwdRet(n)` | `O[t+1+n] / O[t+1] - 1`: buy at the next open, sell at the open `n` bars later | the open of bar `t+1+n` | a return |
| `FwdRet(n, Close)` | `C[t+n] / C[t] - 1`, from this close to the close `n` bars later | the close of bar `t+n` | a return |
| `#PercentRank FwdRet(n)` | the rank of `FwdRet(n)` among the symbols, 0 to 100 | as `FwdRet(n)` | a rank, 0 to 100 |
| `FwdVol(n)`, `n` of at least 2 | the volatility of the next `n` close-to-close log returns, `log(C[t+1] / C[t])` and on | the close of bar `t+n` | a volatility, above 0 |
| a yes/no formula, such as `FwdRet(5) > 0` | 1 when it is true, else 0 | when its last part is known | a probability, 0 to 1 |
| `Barrier(up, down, bars)` | 1 when the profit level `O[t+1] * (1 + up)` is reached before the stop `O[t+1] * (1 - down)` within `bars` bars, else 0 | the close of bar `t+bars` | a probability, 0 to 1 |
| `Barrier(up, down, bars, side = short)` | 1 when the profit level `O[t+1] * (1 - up)` is reached before the stop `O[t+1] * (1 + down)` within `bars` bars, else 0 | the close of bar `t+bars` | a probability, 0 to 1 |
| `TradeWon(Base)` | 1 when the trade of `Base` decided on bar `t` closed with a net profit, else 0 | its last exit fill | a probability, 0 to 1 |
| `TradeRet(Base)` | the net return of that trade: its net P&L over its entry value | its last exit fill | a return |

- **Bars, not days.** `n` counts bars of the test's own bar size, on the dates the data shares. Every symbol on
  bar `t` gets the same "known at" bar. A symbol with no price on a bar the target needs has no value on that row.
  `n` is a whole number or a Parameters name.
- **The trade clock.** `FwdRet(n)` starts at the next open, where a default market order fills, so it matches a
  strategy that buys at the next open and holds `n` bars. `FwdRet(n, Close)` starts at this bar's close.
- **Ranks.** `#PercentRank FwdRet(n)` ranks the symbols that are in the universe on bar `t` and have a value. Ties
  share the average rank. With fewer than 5 such symbols the row has no value. The script's own `#PercentRank`
  breaks ties by symbol name instead, so the two agree only when there are no ties.
- **Volatility.** `FwdVol(n)` is the standard deviation with `n - 1` in the divisor. `StdDev()` in a formula
  divides by `n`, so it reads a little lower on the same returns. The model learns the logarithm of the
  volatility, so its forecast is closer to a typical (median) value than to the average, which is a little
  higher. A forecast never goes below 0.0001 (0.01% a bar), so `0.2 / Risk` is always a number.
- **Yes/no.** Compare `FwdRet(n)` or `FwdRet(n, Close)` with a number or a Parameters name, and join comparisons
  with `and`, `or` and `not`, for example `FwdRet(5) > 0 and FwdRet(5, Close) > 0`. A row whose parts are not all
  known has no value. The forecast is a probability: from a well-calibrated model, 0.6 means "yes" about 6 times
  in 10. The report's calibration table checks this.
- **Barrier.** `Barrier(0.04, 0.03, 10)` asks: bought at the next open, does the price reach 4% above that open
  before it falls 3% below it, within 10 bars? Bars `t+1` to `t+10` are read in order with their High and Low. The
  first bar whose High reaches the profit level makes it 1; the first bar whose Low reaches the stop makes it 0. A
  bar that touches both is decided as a backtest of the same bracket order decides it: the stop when the bar opened
  at or beyond the stop, the profit level when it opened at or beyond that, else the bar's shape (a close above the
  open means the Low came first, so the stop; a close below it means the High came first; a close equal to the open
  is the stop). So the label, the report's outcome and the backtest agree. Neither within the 10 bars is 0. The value always counts as known at the close of bar `t+10`, even when a level was reached on the
  first bar, so a refit never learns from a trade that had not finished its full time. The levels are the ones a
  strategy's bracket `ExitLimit: FillPrice * 1.04` and `ExitStop: FillPrice * 0.97` uses when it has no
  `PriceRound`: each rounded to the tick (the symbol's `TickSize` from a `SymInfoFile`, else 0.01, 0.0001 below a
  price of 1), so an entry at 100.04 has its profit level at 104.04 (104.0416 rounded). A price at or beyond a
  level touches it, compared exactly at the precision the prices are stored in, as the backtest compares them.
  `up` and `down` are
  fractions (0.05 is 5%) or Parameters names, `down` below 1, and `bars` is a whole number from 1. A row has no
  value when the entry open, or the High or Low of a bar read before the answer is known, is missing. A `Barrier`
  is the whole target: it cannot be compared or joined with `and`, `or` or `not`. It forecasts a probability, so
  it works with `logistic`, `trees` and the other models that take yes/no targets.
- **Short Barrier.** `Barrier(0.04, 0.03, 10, side = short)` asks the same for a short sale at the next open: does
  a Low reach 4% below that open before a High reaches 3% above it? A bar that touches both is decided as on the
  long side, mirrored: a close above the open means the Low (the profit level) came first.
  On the short side `up` is below 1 and `down` may be any size above 0. `side = long` may be written; it is the
  default and the pinned line leaves it out. `side` takes only `long` or `short`.
- **Levels as formulas.** `up` and `down` may also be formulas, read on the signal bar `t` for each symbol, like a
  feature. `Barrier(2 * ATR(14) / C, ATR(14) / C, 10)` sets the profit level two ATRs above the entry and the stop
  one ATR below it. The level is known at the close of `t`, before the next-open entry, so a bracket order for that
  entry could use it. The value still counts as known at the close of bar `t+bars`. A level formula follows the
  feature rules ([section 17](#17-what-this-release-refuses-for-learn)), and it may call a Library function
  (`Barrier(Span(2), ...)`). `bars` stays a whole number or a Parameters name.
- **Bad levels.** A row whose level formula is missing, not a finite number, 0 or below, or 1 or more where the side
  needs it below 1 (`down` on the long side, `up` on the short side), has no value. Such rows never stop the run:
  the report counts them (`rows.bad_level`) and adds a note, because a level that is often missing thins the
  training rows. A number level outside these limits is an error when the script is read.
- **Delistings.** When a symbol's data ends, its later rows have no value, unless the instrument data dates a
  delisting on its last bar. Then rows that would sell after that bar are valued at its last close `C[L]`
  (`C[L] / O[t+1] - 1` for `FwdRet(n)`), and still count as known only at bar `t+1+n`. Such a value counts only
  once the delisting day is over: on intraday bars, a row that would be known on the delisting day itself has no
  value, because a later bar that day could still come. A symbol that stops trading for a while and comes back is never
  treated as delisted. `FwdVol` gets no value at a delisting. A `Barrier` stops reading at the delisting bar. A
  level reached by then decides the value at once, as on any other bar. If neither level was reached, the value is
  0, and it counts only once the delisting day is over.
- **Real trades.** `TradeWon(Base)` and `TradeRet(Base)` learn from the actual trades of a strategy, the primary:
  `Base` is a `Template` or a `Strategy` of the script. Before the models train, the run backtests the primary
  alone (the first pass): with the script's data, capital, costs and universe, from the first loaded bar to the test
  end, on the same core as the run. When the Rust core cannot run the primary, the whole run goes to Python, both
  passes, and says why; with `--core rust_only` it stops instead. A
  `Template` primary does not trade in the run itself; a `Strategy` primary also trades, as written. Each trade
  gets one label, on the bar where it was decided: the bar before its entry fill, because the primary enters at the
  next open. `TradeWon` is 1 when the trade's net P&L (costs included, funding too when the run accrues it, partial
  exits summed) is above 0;
  `TradeRet` is that net P&L over the trade's entry value (entry price times shares times point value), so it does
  not depend on the trade's size. The label is known at the trade's last exit fill, which differs from trade to
  trade ([section 13](#13-how-a-learn-trains)). Bars where the primary did not enter have no label; forecasts still
  go wherever the features (and `rows`) allow, so write `rows = <the primary's setup>` to forecast exactly where the
  filtered strategy asks.
- **Trades without a label.** A trade still open at the test end, or closed only by the forced exit at the end of
  the test, has no label yet, and neither has a trade where only part was closed. The first pass always closes its
  book at the test end, so a position still open there counts as open also when the run itself keeps it open. A
  trade closed because the symbol's data ended follows the delisting rule below: with a dated delisting it is known
  once that day is over, without one it has no label. A trade decided on a bar where the symbol is outside the
  universe has no label. The report counts them (`primary` in the JSON).
- **Your own names.** A script may still have its own item named `FwdRet`, `FwdVol`, `Barrier` or `Learn`; it keeps
  its meaning. Such a script cannot use that name as a `Learn` target.

`learn_yes_no.rts` forecasts a yes/no target with logistic regression. It reads only formulas, so it needs no
column package and no trust setting:

<!-- file: examples/columns/learn_yes_no.rts -->
```rts
// learn_yes_no.rts: a yes/no forecast from logistic regression. It needs no outside code.
// Guide: docs/guides/COLUMNS_AND_LEARN.md

Settings:
    DataFile: columns_demo.csv
    StartDate: Earliest
    EndDate: Latest
    BarSize: Daily

Parameters:
    Win: 250

Data:
    IBS: (C - L) / (H - L)
    Stretch: C / MA(C, 20) - 1
    Up: Learn(target = FwdRet(5) > 0, features = [IBS, RSI(C, 2), Stretch], model = logistic, window = Win)

Strategy: Odds
    Side: Long
    EntrySetup: Up > 0.55
    ExitRule: Up < 0.5 or BarsHeld >= 10
    SetupScore: Up
    MaxPositions: 3
    QtyType: Percent
    Quantity: 30
```

`window = Win` reads a Parameters value. `retrain`, `window`, `seed`, `recency` and the numbers of a target may each
be a Parameters name, so `-optimize` can try several values.

`learn_barrier.rts` learns the chance of a 4% gain before a 3% loss within 10 bars, and only on the bars where its
setup holds (`rows = Setup`, [section 14](#14-settings-defaults-and-the-pinned-line)). So the model judges the
setup's own signals, and the strategy takes the ones with the best odds:

<!-- file: examples/columns/learn_barrier.rts -->
```rts
// learn_barrier.rts: the chance that a profit level comes before a stop, learned only where the setup holds.
// Guide: docs/guides/COLUMNS_AND_LEARN.md

Settings:
    DataFile: columns_demo.csv
    StartDate: Earliest
    EndDate: Latest
    BarSize: Daily

Data:
    IBS: (C - L) / (H - L)
    Stretch: C / MA(C, 20) - 1
    Setup: C > MA(C, 50)
    Odds: Learn(target = Barrier(0.04, 0.03, 10), features = [IBS, RSI(C, 2), Stretch], rows = Setup, model = logistic, window = 250)

Strategy: Odds
    Side: Long
    EntrySetup: Setup and Odds > 0.45
    ExitRule: BarsHeld >= 10
    SetupScore: Odds
    MaxPositions: 3
    QtyType: Percent
    Quantity: 30
```

Its report starts with `Learn Odds (rows: Setup): ...`, and the skill and calibration count only the rows where
`Setup` holds.

`learn_barrier_short.rts` is the short side of the same idea, with levels that scale with each symbol's own
volatility: a fall of two ATRs before a rise of one, within 10 bars, on the bars where the price is below its
50-bar average:

<!-- file: examples/columns/learn_barrier_short.rts -->
```rts
// learn_barrier_short.rts: the chance that a short sale reaches its profit level before its stop, with levels
// in ATRs, learned only where the setup holds.
// Guide: docs/guides/COLUMNS_AND_LEARN.md

Settings:
    DataFile: columns_demo.csv
    StartDate: Earliest
    EndDate: Latest
    BarSize: Daily

Data:
    IBS: (C - L) / (H - L)
    Stretch: C / MA(C, 20) - 1
    Setup: C < MA(C, 50)
    Fade: Learn(target = Barrier(2 * ATR(14) / C, ATR(14) / C, 10, side = short), features = [IBS, RSI(C, 2), Stretch], rows = Setup, model = logistic, window = 250)

Strategy: Fade
    Side: Short
    EntrySetup: Setup and Fade > 0.3
    ExitRule: BarsHeld >= 10
    SetupScore: Fade
    MaxPositions: 3
    QtyType: Percent
    Quantity: 30
```

Its report says how the label is made, with the level formulas:
`short: 1 when a Low in bars t+1 to t+10 reaches O[t+1] * (1 - up) before a High reaches O[t+1] * (1 + down) ...,
with up = 2 * ATR(14) / C and down = ATR(14) / C on bar t`. The first 14 bars have no ATR yet, so their rows have no
value and the report notes how many.

`learn_meta.rts` learns from the setup's own trades (meta-labeling). `Base` is a `Template`, so it never trades
here; the `Learn` backtests it alone, labels each of its trades 1 when it made money, and learns that from the
features on the bar where the trade was decided. `Filtered` takes the setup's signals only when the odds are good:

<!-- file: examples/columns/learn_meta.rts -->
```rts
// learn_meta.rts: learn which trades of a setup to take, from the setup's own past trades (meta-labeling).
// Base is a Template: it never trades here. The Learn backtests it alone first, labels each of its trades 1 when it
// closed with a net profit, and learns that from the features on the bar where the trade was decided.
// Filtered takes the setup's trades only when the odds are good. Compare it with Base alone:
//     photontest learn compare learn_meta.rts --strategies Base,Filtered
// Guide: docs/guides/COLUMNS_AND_LEARN.md

Settings:
    DataFile: columns_demo.csv
    StartDate: 2021-02-01
    EndDate: Latest
    BarSize: Daily

Data:
    IBS: (C - L) / (H - L)
    Stretch: C / MA(C, 20) - 1
    Setup: C > MA(C, 50) and IBS < 0.5
    Won: Learn(target = TradeWon(Base), features = [IBS, RSI(C, 2), Stretch], rows = Setup, model = logistic, window = 250)

Template: Base
    Side: Long
    EntrySetup: Setup
    ExitRule: BarsHeld >= 10
    SetupScore: 1 - IBS
    MaxPositions: 3
    QtyType: Percent
    Quantity: 20

Strategy: Filtered
    Using: Base
    EntrySetup: Setup and Won > 0.55
```

Its report adds a line about the first pass (numbers from the demo data):

```text
  rows: 3 pending, 0 valued at a delisting
  primary Base (first pass): 190 trades, 187 labelled, 3 open at the test end, 0 ended without a dated delisting, 0 decided outside the universe
  note: 3 trades of Base were open at the test end (or closed only by the forced exit at the end of the test) and have no label
  note: the rank correlation needs 5 scored trades on one date and no test date has them, so there is no skill to report; the take or skip table is the evidence for these trades
```

Trades are sparse: `Base` holds at most 3 positions, so no date has the 5 trades the rank correlation needs and that
skill is `n/a`. The take or skip table, here on each trade's net return, and `photontest learn compare
learn_meta.rts --strategies Base,Filtered` are the evidence ([Is the filter worth it?](#is-the-filter-worth-it)).
On this made-up data the filter does not help: `Filtered` makes less than `Base` alone.

## 13. How a Learn trains

- **Refits.** A model is trained again on a schedule: by default on the first bar of each month on daily bars, and
  of each week on intraday bars. The model trained on bar `c` uses that bar's close and forecasts from bar `c+1`
  up to and including the next refit bar.
- **Only known outcomes.** A refit on bar `c` trains only on rows whose target was known by the close of bar `c`.
  So a forecast never uses an outcome that was not known when its model was trained.
- **Labels known at different times.** A trade target (`TradeWon`, `TradeRet`) is known at each trade's own exit.
  A refit on bar `c` first keeps only the trades closed by bar `c`, and only then does everything else: its training
  rows, the best single feature baseline (from all those trades together, not date by date) and, with a `budget`,
  the search, whose candidates train only on trades closed before its validation rows and are scored only on
  trades closed by `c`. `TradeRet` trains on the raw return: it is never clipped, because the clip levels of a date
  would read trades still open. A trade's span for `weights = unique` runs to its exit.
- **A rolling window.** Each refit trains on the rows of the last `window` bars. The first refit waits until
  there is enough history: `window` bars, or three years of daily bars (six months intraday) when the window is
  longer. Until then the column is missing. Bars in the data before `StartDate` count as history, so load earlier
  bars to have forecasts from the first test day. A `Learn` never moves the test start.
- **The test end.** Features, targets, models and the report use only bars up to the test end date. Forecasts
  are missing from the test end on.
- **Only some rows.** With `rows = <condition>` a model trains only on rows where the condition holds (not 0 and
  not missing), and forecasts only there; elsewhere the column is missing. The condition is a formula on bar `t`,
  read like a feature and with the same rules.
- **All symbols together.** By default one model learns from all symbols at once, and each date counts the same
  in total, however many symbols it has (with `rows`, over the rows that remain). `pool = symbol` trains one model per symbol on that symbol's rows only.
  Training uses the symbols in the universe on each row; forecasts go to every symbol that has its features.
- **Outliers.** Return and rank targets are clipped to the 1% and 99% levels of each date's known values before
  training. Volatility is clipped the same way, on its logarithm. Yes/no targets are not clipped.
- **Older rows count less, if you ask.** `recency = 250` halves a row's weight for every 250 bars between its date
  and the refit bar. Each date still shares its weight equally among its symbols. Without `recency`, every date
  in the window counts the same.
- **Overlapping labels, if you ask.** A label on bar `t` is decided by bars `t + 1` up to the bar where it is
  known (`t + n + 1` for `FwdRet(n)`, `t + n` for `FwdRet(n, Close)`, `t + bars` for a `Barrier`). Labels of one
  symbol on nearby bars share those bars, so a crowded run of signals tells the model the same story several
  times. `weights = unique` counts that: for each training row, on every bar of its span, it takes 1 over the
  number of the refit's training rows of that symbol that span the bar, and the row's uniqueness is the mean of
  those (López de Prado's average uniqueness). A row's weight is then its date's share times its uniqueness (times
  the `recency` factor when set). A row alone in its span gets uniqueness 1. When every bar has a label, most rows
  get about 1 over the span's length, so the weights barely change; it matters with sparse `rows`, where some
  signals come alone and others in clusters. Only the refit's own training rows count (known by its cutoff, inside
  its window, where `rows` holds), so rows just inside the window start ignore neighbours that fell out of it. The
  report adds `weights: unique (mean uniqueness 0.21)`. The default, `weights = dates`, is the rule above: each
  date shares its weight equally. The audit's placebo ([section 19](#19-stored-fits-the-audit-and-cleaning))
  spans each row over the outcome it holds, a year of bars later, not over the wait before it. The count is done a
  few symbols at a time, so a wide panel with few signals needs no more memory than `weights = dates`.
- **Missing features.** `trees`, `xgboost` and `catboost` handle missing values themselves: they train on and
  forecast every row where at least one feature has a value. Every other model trains only on rows where every
  feature has a value, and its forecast is missing on a row where any feature is missing.
- **Very large panels.** A refit with more than 2,000,000 training rows keeps the same share of every date, drawn
  with the seed, so a rerun repeats it. The report says when this happened.
- **Repeatable.** The same script on the same data gives the same forecasts every time on one machine. Across
  machines and library versions, `trees` forecasts can differ slightly in the last digits.
- **Speed.** `trees`, `random_forest`, `extra_trees`, `xgboost` and `catboost` refits run side by side on up to
  four cores, each fit on one thread. `photontest doctor` shows the learners it found and how many fits run at
  once. `ridge`, `logistic`, `lasso`, `elastic_net` and other `sk(...)` refits run one at a time, because NumPy's
  math library (BLAS) may already use several cores in each. Fits of `ridge`, `logistic`, `trees` and `xgboost`
  are stored, so a later run that needs the same fit reads it instead of training again
  ([section 19](#19-stored-fits-the-audit-and-cleaning)).
  Under `-optimize`, candidates with the same Learn settings and features share their stored fits.

## 14. Settings, defaults and the pinned line

```text
Name: Learn(target = ..., features = [...], rows = ..., model = ..., budget = ..., retrain = ..., window = ..., pool = ..., seed = ..., weights = ..., recency = ..., monotone = [...])
```

`target` and `features` are required. The other keywords are optional, each at most once, in any order:

| Keyword | Values | Default |
|---|---|---|
| `target` | one of the forms in [section 12](#12-targets) | (required) |
| `features` | a list of formulas in brackets, `[IBS, RSI(C, 2)]` | (required) |
| `rows` | a condition formula; train and forecast only where it holds | every row |
| `model` | `trees`, `ridge`, `logistic`, `lasso`, `elastic_net`, `random_forest`, `extra_trees`, `xgboost`, `catboost`, or `sk("module:Class", ...)` | `trees` |
| `retrain` | `Daily`, `Weekly`, `Monthly`, `Quarterly`, `Yearly`, or a number of bars | `Monthly` on daily bars, `Weekly` intraday |
| `window` | a number of bars | 10 years of bars on daily data (2,520 at 252 days a year), 2 years intraday |
| `pool` | `all` (one model for all symbols) or `symbol` (one per symbol) | `all` |
| `seed` | a whole number, 0 or more | `1` |
| `weights` | `dates` (each date shares its weight equally) or `unique` (also by how much a row's label overlaps others, [section 13](#13-how-a-learn-trains)) | `dates` |
| `recency` | a half-life in bars, above 0 | off: every date counts the same |
| `monotone` | one `+1`, `0` or `-1` per feature, `[1, 0, -1]` | off |
| `budget` | `fast`, `normal` or `thorough`: how much to search for the model and its settings ([section 20](#20-auto-search-budget)) | `fast`: no search |

`retrain`, `window`, `seed` and `recency` take a number or a Parameters name. `Ensemble(...)` is not allowed inside `Learn`.
Inside `Learn(...)`, `=` sets a keyword. Inside a target or a feature, the normal formula rules apply: `=` means
"equals" and `C[1]` is the close one bar back. The item's name follows the same rules as a column's name
([section 4](#4-column-in-detail)).

The models:

- **`trees`** is a small gradient-boosted tree model (LightGBM, 200 rounds of trees with at most 15 leaves and a
  depth of 4) with fixed settings. It serves every target. It needs the optional install
  `pip install 'photontest[ml]'`, and on Linux the OpenMP runtime (`libgomp1`; on macOS `brew install libomp`).
  Without LightGBM, `-check` warns and `-test` stops with the fix. PhotonTest never swaps in another model.
- **`ridge`** is linear regression with a small penalty. It is built in and serves return, rank and volatility
  targets.
- **`logistic`** is logistic regression with a small penalty. It is built in and serves yes/no targets.

`ridge` with a yes/no target, or `logistic` with any other target, is an error. Both linear models scale each
feature on the training rows and give a feature with one constant value no weight.

More models, each with fixed settings. Every one uses one thread and the `seed`, so a rerun repeats.
`budget` ([section 20](#20-auto-search-budget)) searches settings around these fixed ones:

| Model | What it is | Install | Targets |
|---|---|---|---|
| `lasso` | scikit-learn `Lasso`, `alpha = 0.005`, on scaled features and a scaled target | `photontest[ml]` | numbers only |
| `elastic_net` | scikit-learn `ElasticNet`, `alpha = 0.01`, `l1_ratio = 0.5`, scaled as `lasso` | `photontest[ml]` | numbers only |
| `random_forest` | scikit-learn random forest: 100 trees, depth at most 6, at least 200 rows a leaf, half the features per split, each tree on a quarter of the rows | `photontest[ml]` | all |
| `extra_trees` | scikit-learn extra trees: 200 trees, depth at most 6, at least 200 rows a leaf, half the features per split | `photontest[ml]` | all |
| `xgboost` | XGBoost: 200 rounds of depth-3 trees, learning rate 0.05, 70% of rows and 80% of features per tree | `photontest[ml_more]` | all |
| `catboost` | CatBoost: 200 rounds of depth-4 trees, learning rate 0.05 | `photontest[ml_more]` | all |

`lasso` and `elastic_net` with a yes/no target are an error that names `logistic`. A missing package stops the run
with the `pip install` line to use, and `-check` warns about it first.

**Any scikit-learn model.** `model = sk("module:Class", name = value, ...)` builds that class with those settings,
for example:

```text
Pred: Learn(target = FwdRet(5), features = [IBS, RSI(C, 2)], model = sk("sklearn.ensemble:HistGradientBoostingRegressor", max_depth = 3, learning_rate = 0.05))
```

- A value is a number, quoted text, `true`, `false` or `None`. A number with a point or an exponent (`1.0`, `1e-4`)
  is a decimal; one without (`100`) is a whole number, as scikit-learn often needs.
- The model needs `fit(X, y, sample_weight = ...)` and `predict`. For a yes/no target it uses `predict_proba`
  when the model has it. A refit window whose rows are all yes (or all no) forecasts that share instead.
- `random_state` is set to the `seed` and `n_jobs` to 1, when the class takes them and the line does not set them.
- A class from `sklearn.linear_model` sees scaled features, as `ridge` does. Other classes see the features as
  they are. Every `sk(...)` class sees the target as it is, so a model that needs positive labels gets them.
- Modules under `sklearn.` are trusted. Any other module needs the same trust as a column
  ([section 2](#2-make-photontest-trust-it)). `-check` and `expand` check the text and the trust, and never import
  the module.
- A row is used only when every feature has a value.

**Monotone.** `monotone = [1, 0, -1]` gives one sign per feature: `1` lets the forecast only rise as that feature
rises (other features held still), `-1` only fall, and `0` leaves it free. It works with `trees`, `xgboost` and
`catboost`; with another model it is an error. For example, a forecast that may only grow with momentum:

```text
Pred: Learn(target = FwdRet(5), features = [ROC(C, 20), IBS], monotone = [1, 0])
```

**Recency.** `recency = 500` makes a row 500 bars older than the refit count half as much:

```text
Pred: Learn(target = FwdRet(5), features = [IBS, RSI(C, 2)], model = ridge, recency = 500)
```

**Rows.** `rows = <condition>` trains and forecasts only where the condition holds, for example only on the bars
where the strategy's setup fires, so the model judges your own signals:

```text
Pred: Learn(target = FwdRet(5), features = [IBS, RSI(C, 2)], model = ridge, rows = C > MA(C, 200) and IBS < 0.3)
```

The condition follows the feature rules of [section 17](#17-what-this-release-refuses-for-learn). The skill is a
correlation across symbols on each date, with at least 5 rows a date, so a condition that leaves few symbols on a
date leaves few scored dates.

**Weights.** With `rows`, signals often come in clusters whose labels share most of their bars. `weights = unique`
makes such a cluster count about as much as one signal alone ([section 13](#13-how-a-learn-trains)):

```text
Odds: Learn(target = Barrier(0.04, 0.03, 10), features = [IBS, RSI(C, 2)], rows = Setup, weights = unique, recency = 500)
```

**The pinned line.** The report prints each `Learn` with every setting filled in, for example:

```text
Learn(target = FwdRet(5), features = [IBS, RSI(C, 2), ROC(C, 5), MomZ], model = ridge, retrain = Monthly, window = 250, pool = all, seed = 1)
```

Paste it back into the script to keep the same settings when a default changes in a later release. The report
also names the library versions it used. `rows`, `budget`, `weights`, `recency` and `monotone` appear in the
pinned line only when they are set (`weights` only as `weights = unique`). With a `budget` and no `model`, the line
has no `model` either. A short `Barrier` shows `side = short`, and a level formula shows as written, with its spaces
collapsed:

```text
Learn(target = Barrier(2 * ATR(14) / C, ATR(14) / C, 10, side = short), features = [IBS, RSI(C, 2), Stretch], rows = Setup, model = logistic, retrain = Monthly, window = 250, pool = all, seed = 1)
```

## 15. The report

`-test` prints one block per `Learn` item after the usual results:

- **The pinned line** ([section 14](#14-settings-defaults-and-the-pinned-line)). With `rows`, the line before it
  names the condition: `Learn Odds (rows: Setup): ...`, and every score below counts only those rows.
- **The label** in prices, and when it is known, for example `O[t+6] / O[t+1] - 1, known at the open of bar t+6`.
  Compare it with when the strategy trades, so a forecast and a fill are not confused.
- **The learner**, its library versions, the number of refits, the first forecast and the last refit bar.
- **Skill.** For return, rank and yes/no targets: on each date, the rank correlation between the forecasts and
  what then happened across symbols (from -1 to 1; 0 is no skill). The report shows its average over dates, with
  `se`, a standard error that allows for overlapping horizons, and the same by year. A value within about two
  `se` of zero is no evidence of skill. For `FwdVol`: QLIKE, a standard loss for volatility forecasts (0 is
  perfect, lower is better), and the forecast error in return units (`rmse`).
- **Baselines**: the best single feature, with its sign, chosen on the training dates only (for `FwdVol`: the
  volatility of the last `n` bars). With any model but `ridge` and `logistic`, also `ridge` (or `logistic`) on the
  same features. Each
  baseline is scored on the rows where it also has a forecast, and the model's score on those same rows is shown
  next to it, so the two compare like with like. A model that does not beat its baselines adds little.
- **Calibration** for a yes/no target: the forecasts in ten bands (0 to 0.1, 0.1 to 0.2, ...), each with its
  average forecast and how often the answer was yes.
- **Take or skip**, only for an item with `rows`, a `Barrier` or a trade target (not for `FwdVol`): what the trades
  the model would take did against the ones it would skip ([Is the filter worth it?](#is-the-filter-worth-it)).
  For a trade target the outcome is the trade's net return, and a forecast counts once its trade has closed by the
  test end.
- **Rows** whose outcome is still unknown at the test end, and rows valued at a delisting. A trade target adds the
  first pass: its trades, how many have a label, how many were still open at the test end, ended without
  a dated delisting or were decided outside the universe.
- **Picks**, with a `budget`: one line saying how often the pick changed, then one line per refit with the pick,
  its validation score, the runner-up and why ([section 20](#20-auto-search-budget)).
- **Notes**, which also show as `info:` lines: the first forecast comes after the test start, rows are still
  unknown at the test end, the horizon is longer than the gap between refits, a refit was sampled down to the
  row cap, no forecast could be scored, or the model's fits are not stored (`not stored (no safe saved format)`). When the data is too short for the first refit, the note gives the
  numbers, for example `no forecast: the first refit needs 250 bars of history, and the data has 200 bars up to
  the test end; load earlier bars or set a smaller window`.

Which rows count: forecasts dated in the test window whose outcome is known by the test end. Forecasts before the
test start are not scored, and the last bars of the window are not scored because their outcome is not known yet.

Where else the report goes:

- `--json` adds the full report under `learn`, and the MCP tool `run_rts_script` shows it too.
- `--output DIR` writes `learn.csv`, and PhotonDesk shows a "Learn skill" table. Both hold the skill by period
  (all dates, then each year) with its `se`, the baselines and the pinned line. The calibration table, the
  take or skip table, the volatility error, the row counts and the notes are only in the printed report and
  `--json` (under `filter`).
- `photontest learn export SCRIPT --out FILE.csv` runs the script as `-test` does and writes every dated forecast:
  `Date` (and `Time` intraday), `Symbol`, and one column per `Learn` item. That is the layout a `DataValueFile`
  item reads, so a notebook can see exactly what the strategy saw. Like `-test`, it prints the core that ran,
  and why it fell back to Python if it did.

### Is the filter worth it?

A `Learn` with `rows = Setup` judges the setup's own signals. Two questions follow: did the signals it rates well do
better than the ones it rates badly, and does a strategy that trades on it beat the setup alone? The report answers
the first; `photontest learn compare` the second.

`learn_filter.rts` has one setup and three strategies: `Base` takes every signal, `Filtered` only those with
`Odds > 0.5`, and `Sized` takes every signal but sizes it by the odds (`Quantity: 10 + 40 * Max(0, Odds - 0.5)`,
from 10% up to 30% of equity). The test starts in 2021, after the first forecast, so all three trade the same dates:

<!-- file: examples/columns/learn_filter.rts -->
```rts
// learn_filter.rts: is the filter worth it? One setup, the odds that its trade reaches a profit level before a stop,
// and three strategies: the setup alone, the setup filtered by the odds, and the setup sized by the odds.
// Compare them: photontest learn compare learn_filter.rts
// Guide: docs/guides/COLUMNS_AND_LEARN.md

Settings:
    DataFile: columns_demo.csv
    StartDate: 2021-02-01
    EndDate: Latest
    BarSize: Daily

Data:
    IBS: (C - L) / (H - L)
    Stretch: C / MA(C, 20) - 1
    Setup: C > MA(C, 50) and IBS < 0.5
    Odds: Learn(target = Barrier(0.03, 0.03, 10), features = [IBS, RSI(C, 2), Stretch], rows = Setup, model = logistic, window = 250)

Template: Common
    Side: Long
    EntrySetup: Setup
    ExitRule: BarsHeld >= 10
    SetupScore: 1 - IBS
    MaxPositions: 3
    QtyType: Percent
    Quantity: 20

Strategy: Base
    Using: Common

Strategy: Filtered
    Using: Common
    EntrySetup: Setup and Odds > 0.5

Strategy: Sized
    Using: Common
    Quantity: 10 + 40 * Max(0, Odds - 0.5)
```

The bars before the test start still train the model. A strategy that reads `Odds` before its first forecast sees a
missing value: `Odds > 0.5` is then false, and a `Quantity` that reads it skips the entry with a note. So start the
test after the first forecast when you compare.

`photontest -test learn_filter.rts` adds these lines to the `Odds` report (numbers from the demo data):

```text
  take or skip: 824 setup signals in the test window (rows holds), 824 with a forecast, 803 with a completed label, 803 scored (both); the lines below use the scored cells
  outcome: the bracket order's return before costs, at the level (at the open when the bar opens beyond it; a bar that touches both exits by the engine's same-bar rule); with neither level, at the close of bar t+10 (a delisting: its last close); hit rate: share of yes labels
  all rows: 803 cells, hit rate 0.4508, mean outcome -0.0001487 (se 0.001556)
  take (forecast > 0.5): 302 cells, hit rate 0.4934, mean outcome 0.002401 (se 0.002316)
  skip (forecast <= 0.5): 501 cells, hit rate 0.4251, mean outcome -0.001685 (se 0.002101)
  take minus all: mean outcome 0.002549 (se 0.001977)
  buckets (forecast range: cells, hit rate, mean outcome (se)): 0.2187-0.4221: 161, 0.4348, 7.894e-05 (0.00305); ...
  note: the bucket edges come from the whole test window after the fact; they are not a rule the strategy could have used
```

How to read it:

- **Coverage first.** The setup's signals in the test window (with `rows`; without it, every member cell), how
  many have a forecast, how many have a label known by the test end, and how many have both. Only those last cells
  are in the lines below.
- **Outcome**, the realized return of each cell: the label for a `FwdRet` target; for `#PercentRank FwdRet(n)` the
  return under the rank; for a yes/no target its widest `FwdRet` part; for a `Barrier` the return of the bracket
  order before costs, on the entry and exit prices rounded to the tick as the backtest books them: the level's
  return when it comes first, the open instead when the deciding bar opened beyond
  the level (the engine's stop and limit gap rule), and with neither level the close of bar `t + bars` (a dated
  delisting: its last close). A bar that touches both levels exits as a backtest would: at the stop when it opened
  beyond the stop, at the profit level when it opened beyond that, else by the bar's shape (a close above the open
  means the Low came first, below it the High, equal the stop), the same rule as the label. A short `Barrier`
  counts a fall as a gain. Costs are left out.
- **Hit rate**: the share of yes labels for a yes/no or `Barrier` target, else the share of outcomes above 0.
- **All rows** is what the unfiltered setup got. **Take** holds the forecasts strictly above the neutral threshold
  (0.5 for a probability, 0 for a return, 50 for a rank), as a strategy writes `Odds > 0.5`; **skip** the rest, so
  a forecast exactly at the threshold is skipped, as the strategy would skip it.
- **Take minus all**: the gain of the filter in mean outcome. Its `se` is paired (take is part of all) and, like
  every `se` here, groups the cells by date and allows for trades that overlap in time (Newey-West with the
  label's horizon), so a crowd of overlapping trades does not count as many independent ones. A difference within
  about two `se` of zero is no evidence that the filter helps. An `se` needs cells on at least the horizon plus 3
  distinct dates (a 10-bar `Barrier`: 13 dates); with fewer it shows `n/a`, and so does take minus all when all the
  scored cells, or the taken ones, are on fewer dates, because a gain seen on a few dates is not evidence.
- **Buckets**: five equal-count bands of the forecast. Their edges are chosen after the fact from the whole test
  window, not a rule the strategy could have used, so do not pick a threshold from them and call the result a test.

`photontest learn compare learn_filter.rts` runs each strategy alone, with the same data, bindings and holdout, and
prints one row each:

```text
learn compare of learn_filter.rts: each strategy run alone on the same data, bindings and holdout (not the shared-capital portfolio run)
strategy              NetProfit      CAGR     MaxDD  Sharpe     MAR  Trades  core
Base                   20652.34    11.07%     5.62%    1.34    1.97     131  rust
Filtered               14925.11     8.11%     5.33%    1.17    1.52      91  rust
Sized                  11581.03     6.32%     2.86%    1.44    2.21     131  rust
```

On this made-up data the filter has no real edge: `Filtered` gives up return, and `Sized` trades less capital
for a smoother curve. On your own data the same two views tell you whether the `Learn` earns its place.

- `--strategies Base,Filtered` runs only those, in that order. A `Template` name runs as its own baseline, as if
  the script had `Strategy: <name>` with `Using: <name>`, so a script whose strategies share a template can compare
  against it without a `Base` strategy. The groups apply to it as to that hand-written strategy: `Combined` without
  `Using` does, a `StatsGroup` without `Using` does not, and a group that lists its members leaves it out.
- `--data`, `--bind`, `--holdout-start` and `--core` work as for `-test` and reach every run; a `--bind` source
  matches the path as written in the script, `?ScriptPath?` included. `--workers N` (1 to 4)
  runs that many at once.
- Each run fits its own `Learn` items; the later runs read the fits from the store
  ([section 19](#19-stored-fits-the-audit-and-cleaning)). A trade target's first pass in each run is the full
  script's: the same primary, groups (such as a `StatsGroup` with `MaxPositions`) and settings, also when the run
  leaves out the primary's `Strategy` or its groups, so the labels and forecasts are those of the full script.
- Each strategy runs alone with the script's capital, so the numbers differ from the strategy lines of a `-test`,
  where the strategies share one account. A `StatsGroup` gets no row: it is a shared-capital view of several
  strategies. A `Template` baseline keeps the script's `Combined` settings (such as `MaxPositions`), as the
  hand-written `Strategy: <name>` would.
- Every row runs on the same core. When Rust cannot run one strategy and it falls back to Python while others run
  on Rust, `compare` prints no table, names the core of each row and exits 1; run it again with `--core python`.
- Files the script saves (`SaveTradesAs` and the like) go to a temporary folder for each run and are not kept; a
  `--bind` of such a file name is ignored, so `compare` never writes your files.

Sizing by a forecast needs nothing new: `Quantity` reads a `Learn` alias like any other formula, at the decision
close, as `EntrySetup` does, on both cores. `learn_forecast.rts` does the same through a Data item (`Size`).

## 16. From Python

In the Python API, `pt.Learn(...)` makes the same item. Pass a list of them in `options["learn"]`. This block
continues the one in [section 8](#8-from-python): it reads `data` and the column `mom_z` from there.

```python
pred = pt.Learn("FwdRet(5)", ["(C - L) / (H - L)", "RSI(C, 2)", "MomZ"], alias="Pred", model="ridge", window=250)
strategy = pt.AdvancedStrategy(
    name="Forecast", side="long", entry_setup="Pred > 0", exit_rule="Pred < 0", setup_score="Pred",
    max_positions=3, qty_type="percent", quantity=0.3,
)
result = pt.run_backtest(strategy, data, options={"feature_providers": [mom_z], "learn": [pred]})
print(result["learn"]["items"][0]["pinned"])
```

- The target, the features and `rows` are formula texts. A feature may read a column (`MomZ` here) or an item of
  `options["library"]`.
- `rows`, `weights`, `recency` and `monotone` are keywords too, for example
  `rows="C > MA(C, 200)", weights="unique", recency=500`. `model`
  takes a name, the `sk(...)` text of [section 14](#14-settings-defaults-and-the-pinned-line), or a dict:
  `model={"sk": "sklearn.linear_model:Lasso", "params": {"alpha": 0.01}}`.
- `alias` is the name strategies and formulas read. The other keywords are those of
  [section 14](#14-settings-defaults-and-the-pinned-line); left out, they take the defaults.
- `pt.Learn(...)` checks the settings and the target at once, and never trains. The run trains.
- `result["learn"]` holds the report of [section 15](#15-the-report).

## 17. What this release refuses for Learn

Each refusal is a clear message that names the `Learn` item.

- **Live and paper trading.** Activation refuses a `Learn` under an intraday test clock, and one that may fit a
  learner other than `ridge`, `logistic` and `trees`: its `model`, or with a `budget` and no `model` any model of the
  budget's list (`thorough`). It also refuses a trade target, and so does `photontest learn fit --deployment`
  ([section 21](#21-live-and-paper-trading)). A deployment without a published fit is refused until its first fit is done
  ([section 21](#21-live-and-paper-trading)).
- **Test dates.** A feature, the `rows` condition or a `Barrier` level that reads `?StartDate` or `?EndDate`, also
  through a Library or Data item. Their value moves with the test window (the data's last bar, a holdout,
  `NumBars`), so a forecast would depend on bars after its date, and a live run would read its own dates.
  Backtests, `-check`, live activation and `photontest learn fit --deployment` refuse it. `-check --mode optimize`
  reads the Learn items of every candidate of the grid, so a read that only one parameter value keeps (such as
  `IF(UseDate, ...)`) is refused before Optimize starts. Write the date as a number. A strategy rule may still read
  them.
- **`Learn(` anywhere but a whole Data item.** Put any arithmetic in another Data item that reads it.
- **Forward names outside a target.** `FwdRet`, `FwdVol`, `Barrier`, `TradeWon` and `TradeRet` anywhere else in a
  script.
- **Primaries of trade targets.** The trade record does not hold the bar where an entry was decided, so this
  release labels only primaries whose decision bar is certain: daily next-open market entries that cannot carry.
  Refused, each with that reason: `AllowMissingBar: True` (a daily order then carries to the symbol's next bar, so
  the fill can come days later), another clock than daily bars, a limit or stop entry, an entry at this close (also
  as the run's `entry_time`), `entry_order_days` above 1, and, from Python, a fill on the decision bar itself
  (`use_prev_bar_for_entries=False` without an entry time and without the RealTest defaults, or
  `live_entry_row_is_decision_bar`) or later (`fill_latency_bars` above 0, or a volume cap with
  `volume_overflow = spill`, where an entry the cap holds back keeps working). Also refused: a primary that is not
  in the script, a Benchmark, an Ensemble block, a primary that scales in (`Pyramiding`, from Python), a primary
  that reads any `Learn`, directly or through Data and Library items (its first pass runs before any forecast
  exists), a primary that reads `?StartDate` or `?EndDate` in any field, directly or through Data and Library items
  (a run binds them from its whole test window, so the first pass and the audit's cuts would read the full run's
  end; write the date as a number), a first pass with futures roll costs applied (the roll cash goes to the
  account, not to the trade record, so a label would leave it out), and a run that charges or credits interest on
  the primary's positions, for the same reason: `ShortLoanIntPct` or `ShortPrcdsIntPct` for a short primary,
  `MarginIntPct` or `RiskFreeRateSym` on a Margin account (margin interest on borrowed cash, either side), and from
  Python `accrue_financing_interest` with a `long_financing_rate_annual` (long) or `short_borrow_rate_annual`
  (short). The message names the setting; set it to 0 for such a run. Interest on idle cash (`CashIntPct`) stays
  allowed: no position holds that cash. `TradeRet` takes no `budget`: the search ranks candidates by the per-date
  rank correlation, which needs 5 trades on one date. `TradeWon` may search.
- **Features that read ahead or read the book.** A feature, the `rows` condition or a `Barrier` level formula, or
  any Data or Library item it reads on the way, may not use `FwdRet`, `FwdVol`, `Barrier`, `UntilTrue` or `#OnePerSym` (which read later bars),
  another `Learn` (so a `Learn` never reads a `Learn`, and there are no loops), `Extern(...)`, or a position or
  trade value such as `BarsHeld`.
- **Models.** `monotone` with a model other than `trees`, `xgboost` and `catboost`, or with a sign count other than
  the feature count; `lasso` or `elastic_net` with a yes/no target; an `sk(...)` module that is not trusted.
- **Ensemble.** `Ensemble(...)` inside `Learn(...)`, and a feature that reads an Ensemble axis or a Data item that
  Ensemble splits into copies.
- **Other clocks.** A `Learn` item below a `BarSize` or `Session` line that changes the clock, or with a clock word
  at the start of its name (`DailyPred`). A feature that reads a Data item on another clock, or a form such as
  `Daily(...)`.
- **Clocked scripts.** In a script whose Data section uses clocks (a `BarSize` or `Session` line, a
  `DataValueFile`, or a name such as `WeeklyClose`), other Data items cannot read a `Learn`, because they are
  prepared before the forecasts exist. A strategy on the test's own bar size can read it. A strategy on its own
  clock (`BarSize: Weekly` in a daily test) cannot.
- **Names.** A name that is already a data column, a column, a Data, Library or Parameters item, or a reserved
  name (see [section 4](#4-column-in-detail)).
- **Modes.** `-scan`, `-orders` and offset sets (`Offsets:`). Also a run that adds symbols with only daily bars, from
  a daily data source, beside intraday data: they change the bar grid that horizons count on.

## 18. Main messages for Learn

Each message names the item in quotes, for example `Learn 'Pred': ...`. The table shows the key words of each
message.

| The message says | Why | What to do |
|---|---|---|
| `model = trees needs LightGBM` | The default model needs the optional install. | `pip install 'photontest[ml]'`, or set `model = ridge` (`logistic` for a yes/no target). |
| `needs scikit-learn`, `needs XGBoost` or `needs CatBoost` | The model needs an optional install. | The `pip install` line in the message: `photontest[ml]` or `photontest[ml_more]`. |
| `module '...' is not trusted` | An `sk(...)` module outside `sklearn.` has no trust. | Trust it as a column module ([section 2](#2-make-photontest-trust-it)). |
| `weights must be dates or unique` | `weights` has another value. | Write `weights = unique`, or leave it out for the default. |
| `monotone works with trees, xgboost and catboost` or `monotone has 2 entries for 3 features` | `monotone` does not fit the model or the features. | Use one of those models, and one sign per feature. |
| `model = ridge predicts numbers` (also `lasso`, `elastic_net`) or `model = logistic predicts yes/no targets` | The model does not fit the target. | Use `logistic` for a yes/no target and `ridge` for the others, or `trees` for any. |
| `the logistic fit did not converge` or `could not solve its Newton step` | The yes/no model (or the `logistic` baseline of `trees`) could not be fitted on one refit's rows. | Use other features or a longer window. |
| `Allowed targets:` | The target is not one of the forms in [section 12](#12-targets). | Use one of the listed forms. |
| `reads future bars; it is allowed only as the target` | `FwdRet`, `FwdVol`, `Barrier`, `TradeWon` or `TradeRet` outside a `Learn` target. | Move it into a `Learn` target. |
| `the primary 'Base' ...; the decision bar is not in the trade record` | The primary of a trade target enters in a way whose decision bar is not certain. | Use daily next-open market entries, without `AllowMissingBar: True`. |
| `the first pass of the Learn primary 'Base': ...` (the run's fallback reason) | The Rust core cannot run the primary, so the whole run went to Python. | Nothing; or change what Rust names. With `--core rust_only` the run stops instead. |
| `the primary 'Base' reads Learn 'Won'` | The primary reads a `Learn`, directly or through Data and Library items. | Give the primary a rule without the `Learn`, often a `Template` the filtered strategy uses. |
| `names 'Base', which is not a Strategy or Template` | The trade target names no strategy of the script. | Name a `Template` or `Strategy`. |
| `TradeRet takes no budget` | A search needs 5 trades on one date to rank its candidates. | Give `TradeRet` a model, such as `model = ridge`. |
| `trades of Base were open at the test end` (a report note) | Their result is not known yet. | Nothing; later data labels them. |
| `Barrier(...) is a whole target` | A `Barrier` compared or joined with `and`, `or`, `not`. | Use the `Barrier` alone as the target. |
| `Barrier's side must be long or short` | The fourth `Barrier` argument is not `side = long` or `side = short`. | Write `side = short`, or leave it out for long. |
| `Barrier's up must be above 0 and below 1` (short) or `Barrier's down must be above 0 and below 1` (long) | A number level is outside its limits. | Use a fraction such as 0.05 for 5%. |
| `level up (...)` or `level down (...)` with `looks at future bars`, `reads Learn` or `needs the run's positions` | A `Barrier` level formula breaks a feature rule. | Remove the forward name, `Learn` or position value from the level; the message shows the path. |
| `rows have no label because a Barrier level formula was missing` (a report note) | A level formula had no usable value on some rows, for example before an `ATR` has enough bars. | Nothing, if the count is small; otherwise check the formula. |
| `looks at future bars` | A feature or the `rows` condition reads a forward name or `UntilTrue`, directly or through other items. | Remove it; the message shows the path. |
| `copies a symbol's value to its earlier bars` | A feature reads `#OnePerSym`, directly or through other items. | Remove it from the feature; the message shows the path. |
| `a Learn may not read a Learn` | A feature reads a `Learn` item. | Use the formulas behind it instead. |
| `needs the run's positions or trades` | A feature reads a position or trade value. | Features may read only market data and formulas over it. |
| `Learn features run on the test bar size only` or `runs on the test bar size only` | A feature or the item is on another clock. | Move the item above `BarSize` and `Session`, or rename it. |
| `are prepared before Learn forecasts exist` | A Data item in a clocked script reads the `Learn`. | Read the `Learn` in the strategy instead. |
| `must be a whole Data item` | `Learn(` inside a formula or in another section. | Give it its own Data item and use that name. |
| `unknown keyword` or `Learn needs target = ...` | A keyword is misspelled or missing. | Use the keywords of [section 14](#14-settings-defaults-and-the-pinned-line). |
| `not available in -scan`, `not available in -orders` or `Offset runs do not take Learn items yet` | The mode does not run `Learn` yet. | Run it with `-test`. |
| `is not a Strategy or Template of the script; valid names: ...` (`learn compare`) | A `--strategies` name is not in the script, or names a Benchmark. | Use one of the listed names. |
| `has no Strategy to run; name a Template with --strategies` (`learn compare`) | The script has only templates. | Name the template: `--strategies <name>`. |
| `the rows ran on different backtest cores (...)` (`learn compare`) | Rust could not run some strategies and they fell back to Python. | Run again with `--core python`. |
| `entries skipped: Quantity was NaN or infinite` | A `Quantity` that reads a `Learn` ran before the first forecast. | Start the test after the first forecast, or write a default, such as `Quantity: IIF(IsNaN(Odds), 10, ...)`. |
| `has no published fit for version` | A live or paper deployment has no fit yet. | Wait for the fit that was started, or run `photontest learn fit --deployment ID`, then enable again ([section 21](#21-live-and-paper-trading)). |

## 19. Stored fits, the audit and cleaning

### Stored fits

Every refit of `ridge`, `logistic`, `trees` and `xgboost` is saved on disk, one small file per refit and model. The
other models have no safe saved format, so they train again on every run, and the report notes it. A later run that would train the same model on
the same rows reads the file instead of training again. "The same" covers the model and its settings, the library
versions, the seed, the cutoff bar and every value of every training row: features and outcomes. So:

- A second run of the same script trains nothing, and its Learn step takes seconds.
- A new bar of data trains only the new refits.
- A corrected price trains again only the refits whose training rows hold it.
- A run that starts earlier reuses the fits of a run that started later (with `budget`, see
  [section 20](#20-auto-search-budget)).

Forecasts and trades are the same whether the fits were stored or trained.

- **Where.** In the folder `learn_fits` inside the PhotonTest data folder: `~/.local/share/photontest` on Linux,
  `~/Library/Application Support/photontest` on macOS, `%LOCALAPPDATA%\photontest` on Windows, or the folder in
  `PHOTONTEST_DATA_DIR`. Set `PHOTONTEST_LEARN_STORE` to a folder to keep the fits there instead, or to `off` to
  turn storing off: then every run trains every model.
- **Size.** At most 2 GB by default; `PHOTONTEST_LEARN_STORE_MAX_GB` sets another limit, for example `10`. At the
  end of each Learn step, the fits used longest ago are deleted first until the store fits. A run whose own fits
  are bigger than the limit warns, because the next run has to train some of them again.
- **Safe files.** `ridge` and `logistic` fits are plain numbers in JSON. `trees` fits are LightGBM's own text
  model, and `xgboost` fits XGBoost's own JSON model. There is no pickle, so a fit file cannot run code. A file that is damaged or cannot be read is deleted,
  and the model is trained again.
- **Several runs at once** can share the store. A file is written whole or not at all.

`photontest learn clean` deletes every stored fit and prints how many and the space freed:

```text
deleted 230 fits, 0.1 MB freed, from /home/me/.local/share/photontest/learn_fits
```

### The audit

`photontest learn audit SCRIPT` runs the script once, as `-test` does, and tests each `Learn` item. It takes the
same `--bind`, `--data`, `--holdout-start` and `--core` options as `learn export`.

- **Placebo.** The same `Learn` trained and scored on outcomes one year of bars later (252 bars on daily data; on
  intraday data, a year of sessions times the bars in each). Its window and its first refit move back by that
  year too, so it learns from the same amount of history. A forecast should know little about the return a year
  away, so the placebo skill should be near zero. When it is more than 3 `se` from zero, the audit warns: part of
  the real skill may come from lasting differences between symbols, or from a leak. Check the features. For a
  `FwdVol` target, volatility persists, so the placebo keeps real skill; the audit prints a note instead.
- **Cut test.** The item is trained again three times, each on data cut at the first forecast in the test window
  of one of its refits (the first, the middle and the last refit that made forecasts there; a refit made before the
  test start that still forecasts in it is cut at its first forecast in the window, so a short test is checked
  too), with outcomes known only up to that refit's date.
  Every forecast up to each cut must match the full run, which is also trained afresh for this. A fit that reads
  any outcome completed after its refit date, even one bar after, is caught. A failure names the first symbol
  and date that changed, with both values, and the command exits with code 1. The cut test trains the models and
  builds the outcomes again; it does not compute the features again, because the feature rules
  ([section 17](#17-what-this-release-refuses-for-learn)) keep them from reading ahead, and a `Column` has its own
  checks ([section 6](#6-look-ahead-checks)). A `Learn` with `Barrier` level formulas or a trade target is the
  exception: for it, each cut run computes the features, the `rows` condition and the levels again on the data cut
  at that date, and backtests a trade target's primary again on the data cut at each refit date, so a `Column` or
  feature provider that reads later bars of its input is caught. Each trade known by then must keep its label, its
  exit and its return (the return within 1e-9; the take or skip table scores it). The cut
  runs and the full run they are compared with never use stored fits, so a second audit still trains them. When the
  cut test cannot run (no forecast of a refit in the test window, too few bars, or a cut run that fails), the audit
  prints `cut test: NOT RUN, so the audit fails: <reason>` and exits with code 1: an audit that checked nothing is
  not a pass.

```text
audit of learn_case.rts: Learn: Pred
core: rust
Learn Pred: audit
  real skill: rank correlation 0.1918 (se 0.0212) over 693 dates
  placebo (labels 252 bars later): rank correlation -0.05397 (se 0.02241) over 189 dates, -2.4 errors from zero
  cut test: PASS (history cut at 2017-07-17, 2019-01-11, 2019-01-24)
```

The placebo trains new models, so the first audit of a script takes about twice as long as its `-test`. A second
audit reads every fit from the store. The placebo needs a year more history than the first refit; with less, it
reports no scored date. In the Python API, `options["learn_audit"] = {}` runs the same audit, and each item of
`result["learn"]` holds its results under `audit`.

## 20. Auto search: `budget`

`budget = normal` (or `thorough`) lets each refit choose its model and settings from a short fixed list, using only
its own training window. `fast`, the default, searches nothing: a script without `budget`, or with
`budget = fast`, runs exactly as before.

<!-- file: examples/columns/learn_auto.rts -->
```rts
// learn_auto.rts: a Learn that picks its own model and settings inside each training window (budget = normal).
// Guide: docs/guides/COLUMNS_AND_LEARN.md

Settings:
    DataFile: columns_demo.csv
    StartDate: Earliest
    EndDate: Latest
    BarSize: Daily

Data:
    IBS: (C - L) / (H - L)
    Stretch: C / MA(C, 20) - 1
    Pred: Learn(target = FwdRet(5), features = [IBS, RSI(C, 2), Stretch], budget = normal, window = 250)

Strategy: Auto
    Side: Long
    EntrySetup: Pred > 0 and C > MA(C, 50)
    ExitRule: Pred < 0
    SetupScore: Pred
    MaxPositions: 3
    QtyType: Percent
    Quantity: 30
```

**What is searched.** Without `model`, a budget tries a ladder of models, each with its own short grid of settings.
With `model`, it tries only that model's grid, and with `thorough` also its `normal` entries (`sk(...)` has no grid,
so `budget` with it is an error).

| Target | `normal` | `thorough` |
|---|---|---|
| return and rank | `ridge`, `trees` | `ridge`, `elastic_net`, `trees`, `extra_trees`, `xgboost`, `catboost` |
| yes/no | `logistic`, `trees` | `logistic`, `trees`, `extra_trees`, `xgboost`, `catboost` |
| `FwdVol` | `ridge`, `trees` | `ridge`, `trees`, `xgboost` |

A ladder model whose package is not installed is left out, and the report says so with the `pip install` line. The
grids, each around the model's fixed settings ("defaults"):

| Model | `normal` | `thorough` |
|---|---|---|
| `ridge`, `logistic` | penalty 1, 0.1, 0.01, defaults (0.001) | penalty 10, 3, 1, 0.3, 0.1, 0.03, 0.01, defaults |
| `lasso` | alpha 0.02, defaults (0.005), 0.001 | alpha 0.05, 0.02, defaults, 0.002, 0.001 |
| `elastic_net` | alpha 0.03, defaults (0.01), 0.003 | alpha 0.03, defaults, 0.003 with l1_ratio 0.8, 0.5 and 0.2, 0.001 |
| `trees` | depth 2 (3 leaves); learning rate 0.1 with 100 rounds; defaults | depth 2 with learning rate 0.1 and 100 rounds; depth 2; learning rate 0.1 with 100 rounds; 1,000 rows a leaf; defaults; depth 6 (31 leaves) with learning rate 0.1 and 100 rounds |
| `random_forest` | depth 4; 50 trees; defaults | depth 4 with 50 trees |
| `extra_trees` | depth 4; 100 trees; defaults | depth 4 with 100 trees |
| `xgboost` | depth 2; learning rate 0.1 with 100 rounds; defaults | depth 2 with learning rate 0.1 and 100 rounds; defaults |
| `catboost` | depth 2; learning rate 0.1 with 100 rounds; defaults | learning rate 0.1 with 100 rounds |

The `thorough` grids of the slow models are small on purpose, to keep a `thorough` run near ten times as long as
`fast`. `lasso` and `random_forest` are searched only when named in `model`.

**How a refit picks.**

1. **A validation part.** The last 20% of the window's rows are held out. Each candidate trains on the rows
   before them, minus a gap as long as the target's horizon, so no training outcome reaches into the held-out
   rows. Nothing after the refit bar is used.
2. **A score.** Each candidate forecasts the held-out rows and is scored with the report's own measure: the rank
   correlation on each date for return and rank targets, log loss for yes/no targets, and QLIKE for `FwdVol`, on
   the observed outcomes, as the report scores them (training still clips them). Each date counts once (with
   `recency`, recent dates count more). All candidates are scored on the same rows.
3. **Stability.** The previous refit's pick stays unless the best candidate scores better by more than one
   standard error. So settings do not jump on noise.
4. **Simpler within noise.** Otherwise, among the candidates within one standard error of the best, the simplest
   wins: linear models first, then shallower trees, then fewer rounds, then the order of the ladder. The standard
   error is that of the date-by-date score difference, allowing for overlapping horizons. When too few dates have a
   score to find it, the best wins.
5. **The fit.** The pick then trains on the whole window, as a `fast` run would, and forecasts until the next refit.

**Stored and repeatable.** The same script on the same data picks the same and forecasts the same. Every
candidate's held-out scores are stored with the fits, so a second run trains no `ridge`, `logistic`, `trees` or
`xgboost` model and makes the same picks; a pick of another model is trained again, as without a budget. A pick
with the default settings shares its stored fit with a `fast` run. Each pick starts from the refit before, so a run
that starts earlier can pick differently at the same refit bar than a run that started later; it still reuses the
stored scores and fits.

**Speed.** A refit trains every candidate once on most of its window, then its pick once more. On a panel of 500
symbols and 10 years with monthly refits, the first run's Learn step took about 3 times as long with `normal` as
with `fast` (`trees`), and about 10 times with `thorough`; a second run took seconds for each.

**Live.** A live or paper deployment accepts a `budget` only when every model it may pick can run live (`ridge`,
`logistic` and `trees`): `normal` qualifies, and `thorough` without a model does not. Activation refuses the others
with a message that names the `Learn` and the models ([section 21](#21-live-and-paper-trading)). Each live refit
searches again, exactly as the backtest's refit on the same bars does, and the deployment forecasts with that
refit's pick.

## 21. Live and paper trading

Live and paper trading is PhotonLive Pro, a separate paid product with a free trial that installs on top of
PhotonTest. This section says how Columns and Learn behave there; the commands below come with it.

A live or paper deployment runs `Column(...)` and `Learn(...)` items on the daily base clock, on either core. Its
orders match a backtest over the same bars: the same bar, side, size, exits and protection.

**Columns.** A column runs inside each step like any other feature provider: it is computed again from the logged
bars, and a replay computes it the same way. Its module, and the helper modules it imports, are saved with the
approved version, and the deployment runs that saved copy. A changed module is refused at the next start
(`engine_version_refused`). Refused at activation: `causal_check = "off"` (the look-ahead check is the proof that
a live value equals the tested one) and a column that reads a provider that runs only in backtests.

**Series.** A live config names each series by an absolute `path` (not `values`); a fresh enable and a deploy refuse
a file that does not read or has no `asof` column (a restart does not check it). Each event reads the file at its
decision time: the decision end D (close - 12:20) for a close event, the trigger time for a `pre_open` event. Rows
taken after that time are ignored, so a later or revised value never changes the event's target; the event's own
value without an `asof` counts as missing (a history row without one counts as known). When no value for the event's own day was taken in time, the last value is used
(`stale: missing`: a missing one) and the step trades on with the warning `series_value_stale`; every symbol and
sleeve trades. In a weights book a series file that does not read holds only the nodes that read it
(`weights_node_held`); a plain column reading it sees missing values (no entries, no exits from its rule), with the
warning `series_value_stale`, and the rest trades (a replay of that event reads it as unreadable again, even after the
file is back). The cycle record (a close event: its frozen
plan) logs the date, value and `asof` each series gave, and the decision time it read them at; a restart, a
replay and a bounded-history roll read the series as of that logged time and take the decision row's logged value,
so a value that arrives later (even one stamped before the decision time) never changes a logged decision. Schedule the data job (for example the paper kit's data-job
runner) to write the day's value before the trigger.

A daily US equities deployment that names an `at: open` series and no `portfolio_options.calendar` uses `XNYS`, so on
the last session before a holiday the open event looks for the value of the next session, not of the holiday.

**Learn never trains inside an order run.** A separate command trains the models and publishes them for the
deployment. Each step only computes the features of its new bars and forecasts them with the published model.
Every forecast the engine used is written to the cycle log, with the model that made it. So a replay, a restart
and a check after the stored fits are deleted all read the same numbers.

**Trade targets are refused.** Activation and `photontest learn fit --deployment` refuse `TradeWon` and
`TradeRet`. Their labels come from a backtest of the primary, and which trades it makes depends on that backtest's
path: where it starts, its starting positions and capital, the positions it holds and `MaxPositions`. A live refit
trains on the deployment's own bars, which can start on another bar and with other capital, so its labels and
models could differ from the backtest that was approved, and it would run a whole backtest inside the refit's time
and memory limits. Forecasting itself would work. A later release can pin the first pass to one start for both and
prove it with a check against a backtest. Until then, a trade target runs in backtests only; a `Barrier` target is
the live form of the same idea.

### Set it up: fit before you enable

1. Enable the deployment. The first enable has no published fit yet, so it is refused with this message:
   `Learn 'Pred' of deployment ID has no published fit for version REF: run photontest learn fit --deployment ID;
   a fit is running now`. Activation saved the bars it read and started the fit in the background.
2. Wait for the fit. Its output is in `refit.log` (the folder is below).
3. Enable again. The deployment starts. An opening uses the published history only when the fit read the same
   bars the opening uses (it records a digest of every input column and of the delisting dates the targets read).
   If they changed since (a revised price or market cap, a corrected delisting date, or a row the opening drops),
   the enable is refused again and a fit on the new bars is started.

You can also run the fit yourself, any time:

```text
photontest learn fit --deployment ID [--data-dir DIR] [--version REF] [--through BAR]
```

`--data-dir` is the daemon's data folder (default `~/.local/share/photontest_live`). Without `--version`, the
command fits the version in the deployment's cycle log. It never touches a broker and never writes the cycle log.
Exit code 0 means published, 2 refused (with the reason), 75 its committed bars are gone (the next run retries).
`--bootstrap` fits the bars the last refused enable saved.

### Where things are

Everything for one deployment and version is in `DATA/learn/DEPLOYMENT/VERSION/`:

| File | What it is |
|---|---|
| `Pred.json` | The publication of `Pred`: the newest refit and the one before it, with their models and, for `pool = symbol`, the symbol of each model. |
| `Pred-<digest>.npz` | The forecasts of every bar up to the newest refit (the history). The two previous files are kept. |
| `bootstrap.json` | The bars the first activation read, for the first fit. |
| `refit.log` | The output of every fit. |
| `fits/` | Stored fits of this deployment ([section 19](#19-stored-fits-the-audit-and-cleaning)). Only a cache. |

Files are written whole or not at all. A publication holds its own models, so deleting `fits/` costs only time.

### Refits

After each run, the daemon checks the bars the run committed. When a refit date has passed and its model is not
published yet, it starts `photontest learn fit` in the background and goes on. A missed run is caught up: the
check always looks at the newest refit date, and a crash before the fit starts is caught at the next run.

- **Limits.** The fit runs at low priority (`nice 10`) with at most 30 minutes (`timeout`) and 8 GB of memory
  (`prlimit --as`).
- **One at a time.** One fit runs per machine, for every daemon and for fits you start by hand; the others wait
  their turn (the time limit covers the wait). The lock is `~/.cache/photontest/learn_fit.lock`, or the file in
  `PHOTONTEST_LEARN_FIT_LOCK` (the shipped systemd unit sets `/run/photontest-live/learn_fit.lock`). A
  deployment version has at most one fit waiting or running (`refit.lock` in its folder): a refused enable or
  deploy that is tried again does not start another.
- **Exactly the committed bars.** The daemon names the session and the last bar it committed; the fit reads those
  bars and no later ones. If that session is gone (a newer opening replaced it), the fit publishes nothing and the
  next run starts a fit on the new bars.
- **Until it is published**, new bars use the last published model. The cycle log marks those bars as `fallback`.
  The backtest would use the newer model there, so these bars can differ from it; that is expected and logged.
- **A refit with no training rows** is published as an empty model. Its bars get no forecast, as in a backtest;
  the older model is never used for them.

### When something goes wrong

| Code | Level | What happens | What to do |
|---|---|---|---|
| `learn_refit_failed` | Warning | The fit exited with an error or was stopped at a limit. Trading goes on with the last published model. The next run starts the fit again. | Read `refit.log`. Run the fit by hand to see the error. |
| `learn_fit_stale` | Degraded, that strategy only | Two refits are due and neither is published, no published model loads, or the forecasts of the new bars could not be computed (they are logged as missing). The strategies that read that `Learn` open no new positions (next open and closing auction). Their exits and stops go on. The other strategies trade. | Fix the fit (see `refit.log`). It clears at the first run where no forecast the strategy reads is stale or missing: a new fit is published and the stale bars are older than the strategy's lookback (`Pred[5]` reads 5 bars back). |
| `engine_version_refused` | Halt, that deployment only | The `Learn` or column settings, its code or a learner library changed from the approved version, or a restart from the broker (a reseed) found no publication. | Install the approved versions, or publish a fit, then enable. |

A symbol without its features on a bar gets no forecast there, as in a backtest. The newest published model must
load: one that does not starts a repair fit at the next run, and an opening waits for it.

**Time.** Each run computes the new bars' forecasts within half of the 300-second step limit, and within half of
the time left before the run's deadline less one minute (the orders and stops need the rest). At the closing
auction it also ends 20 seconds before the entry freeze (15:48:10 New York on a full day). The forecast time
counts inside the step limit. When that time runs out, the new bars' forecasts are logged as missing and the
`Learn` is stale for that run (`learn_fit_stale`). A second forecast job never starts while a late one still runs.
A run with no new bar computes no forecasts and keeps the ones it has; those are still checked, so a forecast made
by a model two or more refits overdue (for example the first run after an enable) is `learn_fit_stale` too, even
when a newer fit was published meanwhile. A strategy that reads the forecast of an earlier bar (`Pred[1]`,
`Avg(Pred, 5)`) stays blocked while any forecast it can read came from such a model, or is missing; its lag
counts in full, also past the bars the session started with, and the block clears once those forecasts are older
than it. Each strategy is judged on its own reads only. Live and paper refuse, at the enable and at a deploy, a
strategy whose read of a `Learn` has no fixed number of bars (`Pred[BarsHeld]`, `EMA(Pred, 5)`, a Data item with
a clock): its block could never clear. The refusal names the strategy and the formula. Read it as `Pred[5]`,
`Avg(Pred, 5)` or `Sum(Pred, 5)`, also inside a Data item without a clock. `Highest(Pred, 5)` and `Lowest(Pred, 5)`
run live as in the backtest. `PercentRank(Pred, 5)` is refused: it skips missing forecasts, so it can read one
further back than 5 bars. In a formula that reads the position (an ExitRule with `BarsHeld`), the Python core that
live trading steps on refuses `Sum(Pred, 5)` at the enable; put the call in a Library item and read that. A
cross-symbol function reads the forecast on its own bar only: `#Avg(Pred)` and `Avg(Mkt, 5)` with
`Mkt: #Avg(Pred)` are admitted, `#Avg(Pred[3])` is refused (a lag inside it runs on symbols without the decision
bar too, which the check leaves out). A stats group limit that reads a `Learn` is refused: a stale forecast blocks
the strategies whose own formulas read it, not a group's members. With UseAvailableBars off, live refuses `MA`,
`Highest`, `Lowest`, `HHV` and `LLV` of a `Learn`, in a strategy formula or a Library item it reads: live would take
them over the bars available, a backtest over full windows only.

**Who is blocked.** A strategy reads a `Learn` when any of its formulas names it, a Data or Library item that
reads it, or the second name the engine gives in Library-data mode (`CanTrade_like` for `CanTrade`, also when
`CanTrade` is the `Learn` itself). A `Learn` behind an exposure cap (`basemaxexposure`, `maxlongnetexposure`,
`maxshortnetexposure`) is read by every strategy.

### Change the version

A new version needs its own publication. A deploy of a version without one is refused, nothing changes, and its
fit is started. Deploy again once it is done. A deploy that changes or removes the model under a strategy that
still holds positions is refused too, also when the same name becomes a Library formula.

### Check it against a backtest

```text
python tools/live_learn_parity.py --log DATA/cycle_logs/DEPLOYMENT.jsonl --artifacts DATA/artifacts [--last N]
```

This tool ships with PhotonLive Pro. It rebuilds the bars from the cycle log, trains the backtest's models on them, and compares every forecast
the deployment used. It prints, for each `Learn`, the largest difference, the cells with a value on one side only,
and the bars where the sign differs. Bars marked `fallback` are listed on their own line and not compared. Exit
code 0 means every value matches to 1e-9 (relative), 1 a difference, 2 bad input. A symbol that joined the panel
mid-run has no logged values before its join bar, and pooled fits leave out its history until the next refit, so
the tool reports those cells as differences.

## Where next

- [LIMITATIONS.md](../LIMITATIONS.md#script-columns-column): what columns cannot do yet, and
  [for Learn](../LIMITATIONS.md#learn-forecasts-learn).
- [Python strategy contract](../reference/PYTHON_STRATEGY_PRODUCT_CONTRACT.md#script-columns): the trust and
  process rules for column code.
- [RTS_LANGUAGE.md](../RTS_LANGUAGE.md): the rest of the script language.
