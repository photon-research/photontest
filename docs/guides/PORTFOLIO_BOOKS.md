# Portfolio books

A book is several strategies (sleeves) that trade one account. This guide shows how to
build one in an `.rts` script with features PhotonTest already has: sizing to a target
volatility, a cap by traded volume, per-symbol and per-day limits, a drawdown brake,
measured trading costs, dividend cash, earnings dates, the exchange calendar, per-sleeve
exposure and script variants from Python.

Every script below is complete. Each runs on one data file, `book_demo.parquet`, that the
first Python block builds. A test (`tests/test_portfolio_books_guide.py`) checks and runs
every block of this guide on a small made-up data set, so the examples stay correct.

The syntax authority is [DSL_REFERENCE.md](../reference/DSL_REFERENCE.md); the `.rts`
language guide is [RTS_LANGUAGE.md](../RTS_LANGUAGE.md). PhotonTest extensions (not in
RealTest) are marked as such.

## 1. Build the data file

A script reads extra columns from its `Settings: DataFile` by name. So the inputs a book
needs (cost features, dividend cash, earnings day counts) are columns you add to the
price panel once.

The block assumes four inputs:

- `panel`: a `(date, symbol)` DataFrame with `O`, `H`, `L`, `C`, `V`, split-adjusted.
- `total_return_close`: the closes adjusted for splits and dividends, on the same index.
- `events`: earnings rows with `symbol`, `report_date`, `timing` and `known_date` (the
  date by whose close the report date was public), as PhotonData `earnings_events`.
- `MODEL`: the measured cost-model folder (`equity_formula.json`,
  `equity_costs_by_symbol.csv`).

```python
from photontest.data_sources.dividends import dividend_cash
from photontest.data_sources.events import earnings_days
from photontest.research.cost_preset import cost_columns, write_cost_library

dates = panel.index.get_level_values("date").unique()
symbols = panel.index.get_level_values("symbol").unique()
book = panel.join(cost_columns(panel, model_dir=MODEL, etfs=["SPY"]))
book["dividend"] = dividend_cash(panel["C"], total_return_close)["dividend"]
book = book.join(earnings_days(events, dates, symbols))
book.to_parquet("book_demo.parquet")
write_cost_library(MODEL, "costs.rts", level="default")
```

The file now has these columns:

| Column | Builder | Meaning |
|---|---|---|
| `O`, `H`, `L`, `C`, `V` | your panel | Split-adjusted prices and volume. |
| `cm_price`, `cm_adv20`, `cm_vol20`, `cm_etf`, `cm_adj_open`, `cm_adj_close`, `cm_adj_mid` | `cost_columns` | Cost-model features through each bar's close. Pass `raw_close=` when your prices are adjusted, so the model sees the price actually traded. |
| `dividend` | `dividend_cash` | Cash per split-adjusted share on the ex-date, 0 elsewhere. |
| `days_to_earnings`, `days_since_earnings` | `earnings_days` | Sessions to the next known report and since the last one. |

`costs.rts` is an include file with the Commission items of section 8. Run
`photontest -check <script>.rts` after each change: it reads the data file's column
names and refuses a script that reads a column the file does not have.

## 2. A base book

Three sleeves: two trend sleeves that form the group `Trend`, and a dip-buying sleeve.
`Calendar: NYSE` (a PhotonTest extension) gives the engine the exchange calendar, so
period ends such as `EndOfWeek` see holidays. Without it, period ends follow Monday to
Friday. Giving the engine option `calendar` a different value is an error.

```rts
// book_base.rts
Settings:
    DataFile: book_demo.parquet
    StartDate: Earliest
    EndDate: Latest
    BarSize: Daily
    AccountSize: 1000000
    Calendar: NYSE

Template: Trend
    Side: Long
    QtyType: Percent
    Quantity: 10
    EntryTime: NextOpen
    ExitTime: NextOpen
    MaxPositions: 3

Strategy: TrendFast
    Using: Trend
    EntrySetup: C > MA(C, 20) and Symbol <> $SPY
    ExitRule: C < MA(C, 20)

Strategy: TrendSlow
    Using: Trend
    EntrySetup: C > MA(C, 50) and Symbol <> $SPY
    ExitRule: C < MA(C, 50)

Strategy: Dip
    Side: Long
    QtyType: Percent
    Quantity: 10
    EntrySetup: C < MA(C, 5) * 0.98 and C > MA(C, 100)
    ExitRule: BarsHeld >= 3
    EntryTime: NextOpen
    ExitTime: NextOpen
    MaxPositions: 3

StatsGroup: Trend
    Using: TrendFast, TrendSlow
```

## 3. Size a group to a target volatility

`Extern(@Trend, StdDev(S.NetPct, 60))` is the volatility of the `Trend` group's own
return: the population standard deviation of its daily `S.NetPct` (profit over the
account's allocation, as a fraction) over the last 60 completed bars. A PhotonTest
extension. The script below scales each trend entry so the group aims at a 0.3% daily
volatility, with leverage capped at 2 by `Min`.

The value is NaN until 60 bars have completed. A NaN Quantity is refused (section 11
shows the count), so the script keeps the plain 10% size (a scale of 1) until then.

```rts
// book_vol.rts
Settings:
    DataFile: book_demo.parquet
    StartDate: Earliest
    EndDate: Latest
    BarSize: Daily
    AccountSize: 1000000

Parameters:
    TargetVol: 0.003
    MaxLev: 2

Library:
    TrendVol: Extern(@Trend, StdDev(S.NetPct, 60))
    VolScale: If(IsNaN(TrendVol), 1, Min(MaxLev, TargetVol / TrendVol))

Template: Trend
    Side: Long
    QtyType: Percent
    Quantity: 10 * VolScale
    EntryTime: NextOpen
    ExitTime: NextOpen
    MaxPositions: 3

Strategy: TrendFast
    Using: Trend
    EntrySetup: C > MA(C, 20) and Symbol <> $SPY
    ExitRule: C < MA(C, 20)

Strategy: TrendSlow
    Using: Trend
    EntrySetup: C > MA(C, 50) and Symbol <> $SPY
    ExitRule: C < MA(C, 50)

StatsGroup: Trend
    Using: TrendFast, TrendSlow
```

Limits of this form:

- It reads completed bars, so it works with `NextOpen` entries, not `ThisClose` ones.
- The group needs two or more strategies. A one-strategy group reads that strategy's
  own statistics.
- `Combined(StdDev(S.NetPct, 60))` is the whole account and
  `StdDev(S.NetPct, 60)` the strategy itself.
- Backtests only: live parity of equity-statistic reads in sizing is not proven (see section 16).
- It resizes new entries only. Open positions keep their size.

## 4. Cap a position by traded volume

`Min(q, k * MA(C * V, 20) / C)` caps a size `q` at the fraction `k` of the symbol's
20-day average dollar volume. Both sides of `Min` are numbers of shares, so the
strategy uses `QtyType: Shares`. Here `q` is $100,000 worth of shares and `k` is 1%.

```rts
// book_adv.rts
Settings:
    DataFile: book_demo.parquet
    StartDate: Earliest
    EndDate: Latest
    BarSize: Daily
    AccountSize: 1000000

Parameters:
    ADVShare: 0.01

Strategy: Dip
    Side: Long
    QtyType: Shares
    Quantity: Min(100000 / C, ADVShare * MA(C * V, 20) / C)
    EntrySetup: C < MA(C, 5) * 0.98 and C > MA(C, 100)
    ExitRule: BarsHeld >= 3
    EntryTime: NextOpen
    ExitTime: NextOpen
    MaxPositions: 3
```

The formula reads the setup bar, so the average includes the setup day's volume, not
the fill day's.

## 5. Cap each symbol across the book

Both trend sleeves can buy the same symbol, so one name can reach 20% of the book.
`MaxSymExp` in the `Combined` group caps every symbol across all sleeves, in percent of
book equity. An entry that would pass the cap is skipped; with `Reduce: True` on the
strategy it shrinks to fit instead.

```rts
// book_symcap.rts
Settings:
    DataFile: book_demo.parquet
    StartDate: Earliest
    EndDate: Latest
    BarSize: Daily
    AccountSize: 1000000

Template: Trend
    Side: Long
    QtyType: Percent
    Quantity: 10
    EntryTime: NextOpen
    ExitTime: NextOpen
    MaxPositions: 3

Strategy: TrendFast
    Using: Trend
    EntrySetup: C > MA(C, 20) and Symbol <> $SPY
    ExitRule: C < MA(C, 20)

Strategy: TrendSlow
    Using: Trend
    EntrySetup: C > MA(C, 50) and Symbol <> $SPY
    ExitRule: C < MA(C, 50)

StatsGroup: Combined
    MaxSymExp: 15
```

The cap counts gross value per symbol: a long in one sleeve and a short in another both
count toward it; they do not offset.

## 6. Limit new trades per day

`MaxNewPos` caps how many new positions a group opens per bar. `MaxEntries` caps how
many entries fill per day. Both count all members of the group together.

```rts
// book_limits.rts
Settings:
    DataFile: book_demo.parquet
    StartDate: Earliest
    EndDate: Latest
    BarSize: Daily
    AccountSize: 1000000

Template: Trend
    Side: Long
    QtyType: Percent
    Quantity: 10
    EntryTime: NextOpen
    ExitTime: NextOpen
    MaxPositions: 3

Strategy: TrendFast
    Using: Trend
    EntrySetup: C > MA(C, 20) and Symbol <> $SPY
    ExitRule: C < MA(C, 20)

Strategy: TrendSlow
    Using: Trend
    EntrySetup: C > MA(C, 50) and Symbol <> $SPY
    ExitRule: C < MA(C, 50)

StatsGroup: Trend
    Using: TrendFast, TrendSlow
    MaxNewPos: 2
    MaxEntries: 1
```

`MaxEntries` counts fills, not orders. RealTest calls it a deliberate selection bias:
which entry gets the slot depends on the order of setups. The Rust core supports only the
form `Max(0, N - PosCount)` for `MaxEntries`, so this book runs on the Python engine (a
`CoreFallbackWarning` says so; `core="rust_only"` would stop instead).

Live, a literal `MaxEntries`, `MaxExposure`, `MaxSymExp` and `MinFreeCash` on one group of
`NextOpen` strategies give the backtest's orders. That is proven on the stub broker through
the scheduled cycle, with a restart, a partly filled entry and fills away from the model's
price (`tests/test_live_caps_equity_e2e.py`). Other group keys run live but are not proven
there yet.

## 7. A drawdown brake on a group

`Extern(@Trend, S.DDPct)` is the `Trend` group's own drawdown: the account statistics
computed on the group's P&L. The script below stops new trend entries while the group is more than 10%
below its peak. Open positions keep their exits.

```rts
// book_brake.rts
Settings:
    DataFile: book_demo.parquet
    StartDate: Earliest
    EndDate: Latest
    BarSize: Daily
    AccountSize: 1000000

Parameters:
    BrakeDD: 0.10

Template: Trend
    Side: Long
    QtyType: Percent
    Quantity: 10
    EntryTime: NextOpen
    ExitTime: NextOpen
    MaxPositions: 3
    SetupSkip: Extern(@Trend, S.DDPct) > BrakeDD

Strategy: TrendFast
    Using: Trend
    EntrySetup: C > MA(C, 20) and Symbol <> $SPY
    ExitRule: C < MA(C, 20)

Strategy: TrendSlow
    Using: Trend
    EntrySetup: C > MA(C, 50) and Symbol <> $SPY
    ExitRule: C < MA(C, 50)

StatsGroup: Trend
    Using: TrendFast, TrendSlow
```

Overfit warning: a drawdown brake is a tested variant, never a default. Its threshold
is easy to fit to the few drawdowns in a backtest. Run the book with and without it
(section 12 shows how), keep it only when it helps across periods, and count every
threshold you tried.

## 8. Measured trading costs

`Include: costs.rts` brings in the Commission items that section 1 wrote. Each item
returns the dollar cost of one fill. Pick the item that matches how the strategy fills
and check the feature timing in section 17.

| Item | Use for |
|---|---|
| `CostOpen` | `NextOpen` entries and exits (opening auction) |
| `CostClose` | `ThisClose` entries and exits (closing auction) |
| `CostMarket` | stop and limit orders (midday market order) |
| `CostStop` | stop and limit orders, times the stop multiplier (1.1) |

An auction order gets the official opening or closing price and pays no spread. `CostOpen` and
`CostClose` charge a small fixed part (1.1 bps at the open for a stock, 0.4 for an ETF, 0.3 at the
close) plus what your own order moves the auction: 0.25 bps for each 1% of daily volatility and
each 1% of the auction. The auction size is estimated as 0.7% of the day's dollar volume at the
open and 8% at the close. Treat the second part as right within a factor of two, count twice as
much for openings of Nasdaq stocks, and keep orders under about 5% of the auction. The fixed parts
were measured in stocks above about $30 a share that trade $100 million or more a day, and in ETFs
above about $25 that trade $10 million or more. For cheaper or thinner names they are an estimate:
use `level="conservative"` there. `CostMarket` and `CostStop` come from the spread model in `MODEL`.

A strategy that fills two ways switches on `IsExit`.

```rts
// book_costs.rts
Include: costs.rts

Settings:
    DataFile: book_demo.parquet
    StartDate: Earliest
    EndDate: Latest
    BarSize: Daily
    AccountSize: 1000000

Strategy: TrendFast
    Side: Long
    QtyType: Percent
    Quantity: 10
    EntrySetup: C > MA(C, 20) and Symbol <> $SPY
    ExitRule: C < MA(C, 20)
    EntryTime: NextOpen
    ExitTime: NextOpen
    MaxPositions: 3
    Commission: CostOpen

Strategy: CloseDip
    Side: Long
    QtyType: Percent
    Quantity: 10
    EntrySetup: C < MA(C, 5) * 0.98 and C > MA(C, 100)
    ExitRule: BarsHeld >= 2
    EntryTime: ThisClose
    ExitTime: NextOpen
    MaxPositions: 3
    Commission: If(IsExit, CostOpen, CostClose)

Strategy: StopOut
    Side: Long
    QtyType: Percent
    Quantity: 10
    EntrySetup: C > MA(C, 50) and Symbol <> $SPY
    ExitStop: FillPrice * 0.95
    ExitLimit: FillPrice * 1.05
    EntryTime: NextOpen
    MaxPositions: 3
    Commission: If(IsExit, CostStop, CostOpen)
```

`level="conservative"` or `"stress"` in `write_cost_library` writes a dearer copy for a
cost-sensitivity row. A fill before a symbol has 10 bars has no cost features: it pays
the scalar commission (0 by default) with a warning. An ordinary RTS run rounds each
fill's commission to cents. See section 17 for a known limit.

## 9. Dividend cash

`Dividends: True` (a PhotonTest extension) pays the data's `dividend` column as cash on
each ex-date: a long receives shares x dividend, a short pays it. Without the line a
`dividend` column is only a formula input and moves no cash. `-check` refuses the line
when the data file has no `dividend` column. `IgnoreDividends: True` on a strategy turns
its dividends off.

```rts
// book_dividends.rts
Settings:
    DataFile: book_demo.parquet
    StartDate: Earliest
    EndDate: Latest
    BarSize: Daily
    AccountSize: 1000000
    Dividends: True

Strategy: HoldSPY
    Side: Long
    QtyType: Shares
    Quantity: 1000
    EntrySetup: Symbol = $SPY
    ExitRule: False
    EntryTime: NextOpen
    MaxPositions: 1
```

`dividend_cash` reads dividends from the step between split-adjusted and total-return
closes. Steps above 10% (special dividends, spin-offs) stay unresolved
(`dividend_known=False`, no cash) unless you pass their amounts in `explicit_amounts`.

## 10. Earnings dates

`days_to_earnings` is the number of sessions to the next report date that was known on
that date (up to 10, else NaN). `days_since_earnings` counts sessions since the last
report's reaction session (0 on it). The script below skips dip entries when a report is
known to be two sessions away or less. It trades when the count is NaN, so decide what
NaN means for your book (see section 17).

```rts
// book_earnings.rts
Settings:
    DataFile: book_demo.parquet
    StartDate: Earliest
    EndDate: Latest
    BarSize: Daily
    AccountSize: 1000000

Strategy: Dip
    Side: Long
    QtyType: Percent
    Quantity: 10
    EntrySetup: C < MA(C, 5) * 0.98 and C > MA(C, 100) and (IsNaN(days_to_earnings) or days_to_earnings > 2)
    ExitRule: BarsHeld >= 3
    EntryTime: NextOpen
    ExitTime: NextOpen
    MaxPositions: 3
```

## 11. Read the results from Python

`run_rts` runs a script and returns its results. Three options help with books:

- `include_pnl_attribution=True` adds `pnl_attribution["exposure"]`: each strategy's and
  each StatsGroup's `long`, `short`, `gross` and `net` exposure as a share of book
  equity, one value per session at its last bar.
- `engine_options={"core": "rust_only"}` runs on the Rust core or stops with
  `RustFallbackRefused` naming the reason. Plain `"rust"` (the default for backtests)
  falls back to the Python engine with a `CoreFallbackWarning`.
- Every strategy row carries `nonfinite_quantity` (count, first 10 symbols, first date)
  when a NaN or infinite Quantity refused entries. The run goes on without them, so check
  it. Without the NaN guard of section 3 the first 60 bars would show up here.

For many runs in a row, such as your own optimisation, `run_rts(..., slim_result=True)` builds only each strategy's
`name`, `bar_dates`, `realtest_period_profit` (dollars after costs, one value a bar, also intraday) and `trades` (a dict of
arrays that `pd.DataFrame` takes), with the numbers of the full result. It runs in Test mode on the Rust core alone, and
refuses a script with `Results`, `Graphs`, a `Save...` file, `TaxRates` or `Offsets`.

```python
import pandas as pd
from photontest import run_rts

result = run_rts("book_vol.rts", include_pnl_attribution=True, engine_options={"core": "rust_only"})
print(result.core_path)  # rust

exposure = result.pnl_attribution["exposure"]
gross = pd.DataFrame({name: sides["gross"] for name, sides in exposure["by_strategy"].items()},
                     index=pd.to_datetime(exposure["dates"]))
gross["Trend"] = exposure["by_stats_group"]["Trend"]["gross"]
print(gross.describe())

for row in result.results:
    if row.get("nonfinite_quantity"):
        print(row["strategy_name"], row["nonfinite_quantity"])
```

## 12. Variants from Python

`variant_source` returns the script text with `Parameters` set by name and a subset of
strategies. `run_script` runs it (it takes the `run_rts` options). The files on disk are
never written. A StatsGroup keeps only the strategies that remain.

```python
from photontest.rts_variants import run_script, variant_source

print(variant_source("book_vol.rts", params={"TargetVol": 0.004}))

no_lever = run_script("book_vol.rts", params={"MaxLev": 1})
trend_only = run_script("book_base.rts", drop=["Dip"])
fast_only = run_script("book_base.rts", keep=["TrendFast"])
no_brake = run_script("book_brake.rts", params={"BrakeDD": 1})  # a brake that never fires
```

An unknown parameter or strategy name raises `KeyError` with the valid names.

## 13. Groups of groups

A StatsGroup can name another group's members with `@`. `Book` below holds `DipA`,
`DipB` and `Trend`. Only the members are copied: the `MaxPositions: 4` of `Dips` limits
the two dip strategies, and `Book` has only its own `MaxExposure`.

```text
StatsGroup: Dips
    Using: DipA, DipB
    MaxPositions: 4

StatsGroup: Book
    Using: @Dips, Trend
    MaxExposure: 80
```

A `Budget:` is not passed on either. Put a Budget on `Dips` or on `Book`, not on both: a
strategy can have one Budget, also when it is reached through `@`.

## 14. Risk-budget weights per sleeve

`risk_budget_weights` runs each sleeve of a fixed-size book alone and, on the last session
of each month, sets one weight per sleeve so that every sleeve adds the same risk (equal
risk contribution over the last 252 daily returns, 126 at least, weight 1.0 before). The
weights have mean 1 and move at most 0.25 per month. A hedge sleeve (`hedge=["Hedge"]`)
stays outside the budget and keeps its own size. Window, frequency and cap are fixed up
front; do not tune them.

`weight_columns` turns the weights into `rb_<sleeve>` columns on the data file's index;
each sleeve's `Quantity` multiplies by its column. Sleeves are StatsGroup or Strategy names
(by default every StatsGroup) and must not share strategies.

```python
import pandas as pd
from photontest.research.risk_budget import risk_budget_weights, weight_columns

weights = risk_budget_weights("book_base.rts", sleeves=["Trend", "Dip"])
print(weights.dropna().head())  # Trend, Dip, decision_date, effective_date

book = pd.read_parquet("book_demo.parquet")
book.join(weight_columns(weights, book.index)).to_parquet("book_rb.parquet")
```

Row t of the weights uses returns through t's close (`decision_date`), so the new weights
first fill on the next session (`effective_date`). A `NextOpen` order reads `rb_Trend` on
its setup bar and fills the next morning. A `ThisClose` order must read `rb_Trend[1]`:
without `[1]` it would size at today's close with weights that need today's close.

```rts
// book_rb.rts
Settings:
    DataFile: book_rb.parquet
    StartDate: Earliest
    EndDate: Latest
    BarSize: Daily
    AccountSize: 1000000
    Calendar: NYSE

Template: Trend
    Side: Long
    QtyType: Percent
    Quantity: 10 * rb_Trend
    EntryTime: NextOpen
    ExitTime: NextOpen
    MaxPositions: 3

Strategy: TrendFast
    Using: Trend
    EntrySetup: C > MA(C, 20) and Symbol <> $SPY
    ExitRule: C < MA(C, 20)

Strategy: TrendSlow
    Using: Trend
    EntrySetup: C > MA(C, 50) and Symbol <> $SPY
    ExitRule: C < MA(C, 50)

Strategy: Dip
    Side: Long
    QtyType: Percent
    Quantity: 10 * rb_Dip
    EntrySetup: C < MA(C, 5) * 0.98 and C > MA(C, 100)
    ExitRule: BarsHeld >= 3
    EntryTime: NextOpen
    ExitTime: NextOpen
    MaxPositions: 3

StatsGroup: Trend
    Using: TrendFast, TrendSlow
```

Compare it with `book_base.rts` as one variant (hl-4y weighted Sharpe, with 2018+ and
2025+). Limits: the weights size new entries only, so a slow sleeve's open positions keep
their old size; the sleeves are run from the fixed-size script, so pass that script, not
the weighted one; a live book would need the data file refreshed each month.

### How much of each finished run?

You tested three strategies, each with the whole account to itself. How much money does each get? The account curve of a
finished run works like a price: buy a third of each, or more of the calm ones, and look at the account that comes out.

First the runs, one folder each. `photontest -test trend.rts --output runs/Trend` makes one, and `pt.write_report` makes
one for a Python run. Here the strategies of `book_base.rts` run one at a time:

```python
import photontest as pt
from photontest.rts_variants import run_script

for name in ["TrendFast", "TrendSlow", "Dip"]:
    pt.write_report(run_script("book_base.rts", keep=[name]), f"runs/{name}")
```

Then the blend:

```python
import pandas as pd
import photontest as pt
from photontest.research.risk_budget import weights_from_returns

runs = ["TrendFast", "TrendSlow", "Dip"]
curves = pd.DataFrame({name: pd.read_csv(f"runs/{name}/equity.csv", index_col="time", parse_dates=True)["equity"]
                       for name in runs}).dropna()
curves = curves[curves.pct_change().abs().gt(0).idxmax().max():]  # from the first day that every run trades
returns = curves.pct_change().dropna()
print(returns.corr().round(2))

weights = weights_from_returns(returns)
month_ends = weights[weights["decision_date"] == weights.index]
equal_risk = month_ends[runs] / len(runs)
equal_money = equal_risk * 0 + 1 / len(runs)
for name, weights in {"equal_money": equal_money, "equal_risk": equal_risk}.items():
    result = pt.backtest_weights(weights, curves[weights.index[0]:], costs=5)  # 5 basis points on money that moves
    print(pt.summary(result))
    print(pt.write_report(result, f"runs/{name}", title=name))
print(equal_risk.tail(1).round(2))
```

You see three things:

- **How alike they are.** Near 1, two runs are the same bet twice. Near 0, one can earn while the other loses.
- **Two reports over the same days**, equal money and equal risk. Equal risk looks back 252 days at each month end (126 at
  least) and moves toward the split at which each run moves the account equally, by at most a quarter of an equal share a
  month.
- **The weights of the last month end**, the ones you would use now.

Two things decide whether the result is right:

1. **Start when every run trades.** A run that still waits for its first trade looks calm and gets too much money. The
   `idxmax` line cuts those days off.
2. **Weights only from the days before.** A month end's weights know nothing later than that day, and the money moves at the
   next close. Weights taken from the whole period have already seen the days you judge them on.

Returns from elsewhere are one more column, added before the `idxmax` line: `curves["Fund"] = (1 + fund).cumprod()`, where
`fund` holds daily returns (0.01 is 1%) by date.

**Now put the ones you keep into one script** and multiply each `Quantity` by its weight, here 0.2, 0.2 and 0.6:

```rts
// book_blend.rts
Settings:
    DataFile: book_demo.parquet
    StartDate: Earliest
    EndDate: Latest
    BarSize: Daily
    AccountSize: 1000000
    Calendar: NYSE

Template: Trend
    Side: Long
    QtyType: Percent
    Quantity: 10 * 0.2
    EntryTime: NextOpen
    ExitTime: NextOpen
    MaxPositions: 3

Strategy: TrendFast
    Using: Trend
    EntrySetup: C > MA(C, 20) and Symbol <> $SPY
    ExitRule: C < MA(C, 20)

Strategy: TrendSlow
    Using: Trend
    EntrySetup: C > MA(C, 50) and Symbol <> $SPY
    ExitRule: C < MA(C, 50)

Strategy: Dip
    Side: Long
    QtyType: Percent
    Quantity: 10 * 0.6
    EntrySetup: C < MA(C, 5) * 0.98 and C > MA(C, 100)
    ExitRule: BarsHeld >= 3
    EntryTime: NextOpen
    ExitTime: NextOpen
    MaxPositions: 3
```

`photontest -test book_blend.rts --output runs/book` is the test that counts, and the script is what you can trade. In one
account the strategies share the cash: what one leaves idle is there for the others, so there may be room for larger sizes.
Past the cash the account borrows. `AccountType: Cash` under `Settings:` stops that: a buy then gets only the shares the
cash still pays for.

## 15. Books of sleeve files

Keep each sleeve in its own file. The book is then a short file of `Include:` lines plus
one StatsGroup per sleeve with a `Budget:`. There is no new syntax: `Include`,
`Namespace` and `#ifdef standalone` are RealTest's, and `Budget` is the PhotonTest
extension on StatsGroups.

Rules for a sleeve file:

- Start it with `Namespace: <sleeve>`. Its Parameters, Data and Library names become
  `<sleeve>.<name>`, for example `dip.Size`, so two sleeves can each have a `Size`.
- Put its `Import:` and `Settings:` between `#ifdef standalone` and `#endif`.
  `standalone` is true only for the file you run. Run the sleeve file and it uses its own
  settings; include it in the book and the book's settings apply.
- Strategy names are not namespaced, so they must be unique across all the book's files.
  The same strategy name in two files is an import error.

```rts
// dip_sleeve.rts
Namespace: dip

#ifdef standalone
Settings:
    DataFile: book_demo.parquet
    StartDate: Earliest
    EndDate: Latest
    BarSize: Daily
    AccountSize: 1000000
    Calendar: NYSE
#endif

Parameters:
    Size: 10

Strategy: Dip
    Side: Long
    QtyType: Percent
    Quantity: Size
    EntrySetup: C < MA(C, 5) * 0.98 and C > MA(C, 100)
    ExitRule: BarsHeld >= 3
    EntryTime: NextOpen
    ExitTime: NextOpen
    MaxPositions: 3
```

```rts
// trend_sleeve.rts
Namespace: trend

#ifdef standalone
Settings:
    DataFile: book_demo.parquet
    StartDate: Earliest
    EndDate: Latest
    BarSize: Daily
    AccountSize: 1000000
    Calendar: NYSE
#endif

Parameters:
    Size: 10

Strategy: TrendFast
    Side: Long
    QtyType: Percent
    Quantity: Size
    EntrySetup: C > MA(C, 20) and Symbol <> $SPY
    ExitRule: C < MA(C, 20)
    EntryTime: NextOpen
    ExitTime: NextOpen
    MaxPositions: 3

Strategy: TrendSlow
    Side: Long
    QtyType: Percent
    Quantity: Size
    EntrySetup: C > MA(C, 50) and Symbol <> $SPY
    ExitRule: C < MA(C, 50)
    EntryTime: NextOpen
    ExitTime: NextOpen
    MaxPositions: 3
```

```rts
// book_sleeves.rts
Settings:
    DataFile: book_demo.parquet
    StartDate: Earliest
    EndDate: Latest
    BarSize: Daily
    AccountSize: 1000000
    Calendar: NYSE

Include: dip_sleeve.rts
Include: trend_sleeve.rts

StatsGroup: DipSleeve
    Using: Dip
    Budget: 40

StatsGroup: TrendSleeve
    Using: TrendFast, TrendSlow
    Budget: 60
```

Each sleeve trades its Budget share of its own size: `Dip` sizes at `(dip.Size) * (40 / 100)`.
With `Budget: 100` and the same settings, a sleeve file run on its own gives the same
trades and equity as its unit in `alone()` of the book.

A Library that several sleeves use goes in its own file that starts with `Namespace: None`,
so its names stay global. Include it from every sleeve that calls it; a file is read only
once, however often it is included. Without `Namespace: None` its items would take the
namespace of the first sleeve that includes it, and no sleeve could call them by their
plain names (`-check` reports an unknown variable).

```text
book.rts            Settings, Include lines, StatsGroups with Budget
shared_lib.rts      Namespace: None, then Library: UpTrend, Stretch
sleeves/dip.rts     Namespace: dip, #ifdef standalone, Include: ../shared_lib.rts
sleeves/trend.rts   Namespace: trend, #ifdef standalone, Include: ../shared_lib.rts
```

`tests/fixtures/rts_books` in the PhotonTest repository is this layout as a complete,
tested example.

From Python, a sleeve's parameters take their namespaced names. A plain `Size` raises
`KeyError` listing `dip.Size` and `trend.Size`.

```python
from photontest.rts_variants import alone, run_script

smaller_dip = run_script("book_sleeves.rts", params={"dip.Size": 5})
for unit in alone("book_sleeves.rts")["units"]:
    print(unit["unit"]["name"], unit["metrics"].get("Sharpe"))
```

One trap: a Parameters name defined in two files without a Namespace is one parameter, and
the later definition silently replaces the earlier one. `-check` warns when that happens
and names both files.

## 16. An ensemble as one and as its parts

`Ensemble` (a PhotonTest extension, see
[RTS_LANGUAGE.md](../RTS_LANGUAGE.md#ensembles-photontest)) turns one block into one
strategy per setting. Below, `Trend` becomes `Trend__Len10`, `Trend__Len20` and
`Trend__Len50`, each with a third of the 30% `Quantity`, plus a StatsGroup `Trend` that
holds the three.

```rts
// book_ensemble.rts
Settings:
    DataFile: book_demo.parquet
    StartDate: Earliest
    EndDate: Latest
    BarSize: Daily
    AccountSize: 1000000

Parameters:
    Len: 10, 20, 50

Strategy: Trend
    Ensemble: Len
    Side: Long
    QtyType: Percent
    Quantity: 30
    EntrySetup: C > MA(C, Len) and Symbol <> $SPY
    ExitRule: C < MA(C, Len)
    EntryTime: NextOpen
    ExitTime: NextOpen
    MaxPositions: 3

Strategy: Dip
    Side: Long
    QtyType: Percent
    Quantity: 10
    EntrySetup: C < MA(C, 5) * 0.98 and C > MA(C, 100)
    ExitRule: BarsHeld >= 3
    EntryTime: NextOpen
    ExitTime: NextOpen
    MaxPositions: 3
```

Every copy is an ordinary strategy with its own stats row and trades. The StatsGroup
`Trend` is the ensemble as one: its stats row, `by_stats_group` in the P&L attribution and
`Extern(@Trend, ...)`. `ensemble_view` puts both side by side from one run with
`include_pnl_attribution=True`. It makes no new runs.

- `whole`: the StatsGroup. `copies`: each copy with its axis values.
- `contributions`: daily P&L divided by the prior day's book equity, one column for the
  whole and one per copy. The copies add up to the whole.
- Metrics: total `pnl`; `annual_full`, `annual_2018+`, `annual_2025+` (mean daily
  contribution x252); `sharpe_` for the same periods; `hl_sharpe` with a 4-year half-life
  (None for a run shorter than four years).
- `grids`: the copies laid out by their axis values, one grid per pair of axes (a line for
  one axis). A cell with more than one copy (a third axis) adds their contributions.

These are in-book contributions from one run, not each copy run alone and not the effect
of removing it. The grid describes the run; it does not pick a setting, and it has no
plateau score. For keep-or-drop evidence use the leave-one-out runs of the book report.

```python
from photontest import run_rts
from photontest.research.book_report import build_book_report
from photontest.research.ensemble_view import ensemble_view
from photontest.rts_import import parse_rts_file

result = run_rts("book_ensemble.rts", include_pnl_attribution=True)
trend = ensemble_view(result, parse_rts_file("book_ensemble.rts"))["Trend"]
print(trend["whole"]["metrics"]["sharpe_full"])
for copy in trend["copies"]:
    print(copy["name"], copy["axes"], copy["metrics"]["annual_full"])
print(trend["grids"][("Len",)]["sharpe_full"])

# The book report counts the block as one unit and adds an Ensembles section.
report = build_book_report("book_ensemble.rts", benchmark="SPY", units="strategies")
print(report["units"])  # {'Trend': ['Trend'], 'Dip': ['Dip']}
```

`write_book_report_html` shows each ensemble as one row with its copies indented
underneath, and a heatmap per pair of axes (a bar chart for one axis).

In live, each copy is its own owner with its own orders and recon line; see
[RTS_LANGUAGE.md](../RTS_LANGUAGE.md#ensembles-photontest).

## 17. A weights sleeve beside the rule sleeves

A sleeve can also trade weights: Python functions that return target weights per date and symbol, blended in a tree of
nodes with slots (close to close, overnight, day), risk overlays and event overlays such as a hedge or an interval
cap. One target strategy, the *weights sleeve*, trades the tree at each open and each close, on the same account as the
rule sleeves (`my_book`, `rule_sleeves` and `data` are your own; `examples/weight_books/run_sample_book.py` is a
complete runnable copy):

```text
import photontest as pt

core = pt.weights("Core", my_book, weight=0.6)  # my_book = t.book(...), on 60 % of the account
result = pt.run_backtest_advanced_fast([core, *rule_sleeves], data, initial_capital=1_000_000)
```

In a script, `Node:` sections write the tree, a strategy with `Weights: Core` trades it, and a StatsGroup `Budget: 60`
is that `weight`. Which form fits (a table of
weights, one formula, a tree) and how to start: the [weight books guide](WEIGHT_BOOKS.md); every block and rule: its
[reference](../reference/WEIGHT_BOOKS_REFERENCE.md). The drawdown brake and volatility target of sections 3 and 7 size rule sleeves from their realized equity; the book's
`t.vol_target` and `t.drawdown_brake` work on its model returns inside the book instead.

## 18. Known limits

- The default `CostMarket` and `CostStop` use `[1]` on all exits. This protects ThisClose
  rule exits and forced closes from fill-bar features and reads one bar early on NextOpen
  and resting stop and limit exits. `write_cost_library(..., fill_kind=True)` applies `[1]`
  only to stop and limit exits. It keeps close-timed stop and limit exits off their fill bar
  and reads one bar earlier than needed on resting intrabar exits. NextOpen market exits
  use the last completed bar. ThisClose rule exits and forced closes read their fill bar
  with this option, which requires the Python loop or Numba.
- Earnings: `days_to_earnings` needs dated evidence that the schedule was public (the
  `known_date` column). Without it the value is NaN, because a final report date does not
  show when it was known. `earnings_days(..., assumed_schedule=n)` gives a research proxy
  (dates assumed public `n` sessions ahead) and marks it in an `assumed_schedule` column;
  it is not point in time.
- Volatility targeting and the drawdown brake read equity statistics. They work in
  backtests on the Python loop and the Rust core, also in target sleeves and with close
  entries; live parity is not proven.
- Sizing from strategy equity live: a `Quantity` that reads `OwnEquity` or the strategy's own
  drawdown (`RTDDPct`) can differ from the backtest by a share or more on a bar where the same
  strategy also exits at the open. The backtest counts that exit at the open's price before it
  sizes the entry; live decides at the close before, when that price is unknown.
