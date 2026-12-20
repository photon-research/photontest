# Quick start

Install PhotonTest on Linux x86-64 with Python 3.12 and run a real backtest in a
few minutes. The first run downloads free daily ETF prices. You need no data
file, broker account, API key or RealTest installation.

## 1. Install

One command, no root (it brings Python 3.12 and the prebuilt Rust core):

```bash
curl -LsSf https://raw.githubusercontent.com/photon-research/photontest/main/install.sh | sh
```

Other ways (a pip install into your own environment, or from source) are in the
[README](../../README.md#quick-start) and the [setup guide](../../SETUP.md).

## 2. Run the quickstart

```bash
photontest doctor
photontest quickstart
```

`photontest quickstart` downloads daily prices for nine ETFs from Yahoo Finance
(about 10 seconds), runs the **Classic ETF Portfolio** on the Rust core and
prints the book against SPY:

```text
PhotonTest quickstart: Classic ETF Portfolio
  Prices   Yahoo Finance, 9 ETFs, 2006-02-06 to 2026-12-17 (downloaded now)
  Backtest 2007-02-08 to 2026-12-17, rust core, 4.1 s, costs included

                         Book      SPY
  Annual return         11.7%    10.4%
  Worst drop            17.3%    55.2%
  Sharpe ratio           1.01     0.60
  $100,000 became       $905k    $710k
```

Your numbers will differ a little: Yahoo revises old prices, and each month adds
new ones. The full report is
`~/PhotonTest/reports/classic_etf_portfolio/report.html`. It shows the account
against SPY and against the rotation's eight funds held in equal parts, how much
it holds and what it pays for borrowing, the drops, every year, the effect of
higher costs, of trading one session later and of Leverage 1, how the book was
picked and what can change the result. Past results, not a recommendation.

The book, in plain words: five textbook rules share one account. A monthly
rotation (40%) holds the three strongest of eight stock, bond, gold and
commodity ETFs, only those with a positive score (an empty slot holds SHY); a monthly SPY-or-TLT switch (10%) holds the one that rose more
over three months; a trend part (15%) holds TLT and GLD while each is above its
200-day average. Two month-end parts hold TLT (20%) and IEF (20%) over each
month's last five sessions, bought and sold at the close. The shares are at
Leverage 1; the book runs at Leverage 1.5 and borrows at 5% a year when the
parts add up to more than the account. Every fill pays 1 basis point (0.01%) of
slippage plus $0.0035 a share.
The script is
[`photontest/quickstart/classic_etf_portfolio.rts`](../../photontest/quickstart/classic_etf_portfolio.rts).

What the quickstart leaves on your computer:

- `~/PhotonTest/scripts/classic_etf_portfolio.rts`: your copy of the script, to change.
  An existing copy is never replaced. If it came from a PhotonTest before the
  December 2026 book change (six parts, with a QQQ dip), rename it and run
  `photontest quickstart` again to get the current book.
- `~/PhotonTest/scripts/data/quickstart_etfs.parquet`: the prices. Later
  runs reuse them; `photontest quickstart --refresh` downloads newer bars.
- `~/PhotonTest/reports/classic_etf_portfolio/`: `report.html`, `equity.csv`,
  `trades.csv` and `summary.json`.

Options: `--offline` runs the same book on made-up prices (labeled as such, in
their own report folder), `--json` prints the summary for scripts and AI
agents, `--output DIR` writes the report elsewhere, `--no-open` keeps the browser
closed.

## 3. Open it in PhotonDesk

```bash
python -m pip install -e ".[gui]"
photondesk
```

A fresh PhotonDesk opens your copy of the book. Press Ctrl+Enter to run it. See
the [PhotonDesk README](../../photondesk/README.md).

## 4. Change the book

Open `~/PhotonTest/scripts/classic_etf_portfolio.rts` in PhotonDesk or any editor.
For example, score the rotation's funds on six-month returns only:

```text
    Score: ROC(C, 126)
```

Save it and run your version:

```bash
photontest -test ~/PhotonTest/scripts/classic_etf_portfolio.rts --core rust_only --output ~/PhotonTest/runs/six_month
```

It prints the run's annual return, drawdown and Sharpe ratio, one line per
part, and writes `summary.csv`, `trades.csv` and `equity.csv`. Compare them with
the original book (11.7%, 17.3% and 1.01 on our run).

`photontest quickstart` always runs the original script, so its report stays
comparable. The [RTS language guide](../RTS_LANGUAGE.md) explains every line.

## 5. Write a backtest in Python

Save this as `first_backtest.py` and run it with `python first_backtest.py`. It
uses the prices the quickstart saved. The `rust_only` option requires the fast Rust
core. By default, PhotonTest uses Rust for these backtests and can fall back to
the Python engine.

```python
import pandas as pd
import photontest as pt
from photontest.quickstart import data_path

# The nine ETFs `photontest quickstart` downloaded, indexed by (date, symbol).
data = pd.read_parquet(data_path())

strategy = pt.AdvancedStrategy(
    name="TrendDemo",
    side="long",
    entry_setup="C > MA(C, 200) and ROC(C, 20) > 0",
    setup_score="ROC(C, 20)",
    exit_rule="C < MA(C, 200)",
    max_positions=3,
    qty_type="percent",
    quantity=0.3,
)
# use_available_bars=False: MA(C, 200) waits for 200 bars. The Python API default
# averages the bars it has so far, as RealTest's UseAvailableBars: True does.
result = pt.run_backtest_advanced_fast(
    strategy, data, initial_capital=100_000,
    options={"core": "rust_only", "use_available_bars": False},
)
assert result["core_path"] == "rust"

print(pt.summary(result))
trades = pt.trades_frame(result)
print(trades[["symbol", "entry_date", "exit_date", "entry_price", "exit_price", "shares", "pnl"]].head())
metrics = pt.calculate_metrics(result)
print(f"Final equity {result['final_equity']:,.2f}  Sharpe {metrics['Sharpe']:.2f}  MaxDD {metrics['MaxDD']:.2f}%")
```

What the pieces mean:

- **Data** is one pandas DataFrame indexed by `(date, symbol)` with columns `O`, `H`,
  `L`, `C` and `V`. Every loader in PhotonTest returns this shape.
- **`entry_setup`** is the condition a symbol must meet to become a candidate.
  **`setup_score`** ranks candidates when there are more than free slots.
  **`exit_rule`** closes a position. The expression language is described in
  [`DSL_REFERENCE.md`](../reference/DSL_REFERENCE.md).
- **`max_positions=3`** and **`quantity=0.3`** with `qty_type="percent"` hold at most
  three positions, each sized at 30% of equity.

## 6. Reading the results

The result is a plain dictionary. The parts you will use most:

- `pt.summary(result)` prints the headline numbers. `NetProfit` is in account
  currency. `ROR` is the annualized return as a fraction (0.037 means 3.7%).
  `MaxDD` is the largest drawdown in percent. `Sharpe` is the Sharpe ratio. `Trades`
  is the number of trades. When a run makes no trades, the summary adds a hint about why.
- `pt.trades_frame(result)` gives one row per trade with dates, prices, `shares`,
  costs and `pnl`. Shares can be fractional: pass
  `options={"core": "rust_only", "qty_round_step": 1}` to
  `run_backtest_advanced_fast` for whole shares.
- `pt.calculate_metrics(result)` returns the full metrics dictionary. The metric
  definitions are in [`METRICS_README.md`](../reference/METRICS_README.md).
- `result["equity_curve"]` holds account equity on each bar of
  `result["bar_dates"]`, and `result["final_equity"]` is its last value.

Engine options (costs, rounding, timing, intraday settings) are listed in
[`ENGINE_OPTIONS_QUICK_REF.md`](../reference/ENGINE_OPTIONS_QUICK_REF.md). Read
[`LIMITATIONS.md`](../LIMITATIONS.md) before relying on results.

## Python engine warmup

The Python engine can spend several minutes compiling on its first run.
`photontest warmup` builds and verifies the cache. To check a warm cache, run
`photontest warmup --check`. Use the same user and `NUMBA_CACHE_DIR`, if set, for
warmup and later runs.

## Next

- [Find more examples](../../examples/README.md).
- An offline tour on made-up prices that saves a daily and an intraday run for
  PhotonDesk: `photontest-example research-journey --output ./photontest-demo-results`.
- [Step sessions](STEP_SESSIONS.md): continue a run as new bars arrive.
- [Import a RealTest script](IMPORT_REALTEST_SCRIPT.md).
