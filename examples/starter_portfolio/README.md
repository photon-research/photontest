# Starter portfolio

This source example needs your own adjusted daily market data. See
[Running it](#running-it) for the file format and symbols.

A five-sleeve book on one shared cash account. Four of the sleeves are
frozen recipes that already ship in `examples/strategy_library/`, reused
unchanged. The only new module here is the crypto sleeve, and it is the gold
sleeve's rule pointed at a different symbol, so it adds no new parameter.

The example uses fixed weights and rule settings.

## The sleeves

| # | Sleeve | Weight | Trades | Rule |
|---|---|---|---|---|
| 1 | QQQ dip | 20 % | QQQ | buy when IBS = (C−L)/(H−L) is below 0.2; sell when the close clears the prior session's high |
| 2 | Large-cap stock momentum *(optional)* | 25 % | point-in-time S&P 500 members | each month end rank by 12-1 month return, hold the top ten, only while SPY is above its 200-day average |
| 3 | Crypto ETF trend | 10 % | IBIT | hold while the close is above its 200-day average, otherwise cash |
| 4 | Gold trend | 20 % | GLD | hold while the close is above its 200-day average, otherwise cash |
| 5 | Simple ETF rotation | 25 % | SPY, EFA, IEF, VNQ, DBC | each month end hold a fifth of the sleeve in each ETF above the average of its last ten month-end closes |

Sources: Faber (2007) for sleeves 3, 4 and 5; Pagonidis, *The IBS Effect*
(2013/2014) for sleeve 1; Jegadeesh and Titman (1993) for sleeve 2. Each
imported module's docstring carries its own reading and adaptations.

Sleeves 3 and 4 are the **same rule on two assets**. That is the point: one
number, 200 days, frozen on other assets before either sleeve existed, and left
alone.

## Size: how much of the pool each sleeve uses

The sleeve shares above are the **v1** sizing. They sum to one, so a sleeve
sitting in cash leaves its share idle and the book is only about 40 % invested
on an average day. That is cautious.

`--size` scales what every sleeve actually trades, and it is the only number
that changes:

| `--size` | Shares sum to | Account | What it did, 2018-2025, 1 bp |
|---|---|---|---|
| 1.0 | 100 % | cash, capped at 100 % gross | 6.8 % a year, 5.6 % volatility, 6.9 % worst fall |
| 2.0 | 150 % | margin, gross allowed to 200 % | 12.9 % a year, 10.9 % volatility, 13.6 % worst fall |

SPY over the same stretch returned 14.4 % a year with a 33.7 % fall. Doubling
the size roughly doubles both return and risk and moves Sharpe by less than
0.04, which is what scaling a portfolio is supposed to do. It is not extra
skill and this example does not claim any.

Two things scale with `--size` automatically, and both matter:

- **The per-symbol admission cap.** A sleeve asked to hold 40 % of equity under
  a 40 % per-symbol cap has half its entries refused whenever the price moves
  between signal and fill. The cap is `SYMBOL_CAP * size`.
- **The account.** Above 100 % gross the book becomes a margin account, borrows
  only when sleeves overlap, and pays `MARGIN_RATE` (6 % a year) on the borrowed
  balance. Idle cash still earns nothing, which is the conservative asymmetry.
  At size 2.0 the book is above 100 % gross on about one session in five and
  never exceeds about 140 %, so the borrowing costs roughly 20 to 40 bps of
  annual return.

## Timing, costs and caps

- Signals are read at a session's close; every order fills at the **next open**.
- One shared cash account, `usd_cash_equities`, no borrowing.
- Gross exposure capped at 100 %, any single symbol at 40 %. These are
  admission controls: a mark can drift past a cap between decisions, and the
  engine does not continuously liquidate.
- Weights are sizing bases read off current account equity, so there is no
  scheduled rebalance of holdings. Realised sleeve weights do drift from their
  targets, by design.
- Cash earns nothing.

The frozen A1 recipe normally enters and exits on the signal bar's own close.
This book moves it to the next open. A close-based signal filled at that same
close is flattering in a direction you cannot trade: entries fire only when the
close sits in the bottom fifth of the day's range, where a real
market-on-close order tends to fill above the print. Over 2008-2017 the switch
costs about 0.13 percentage points of annual return and 0.01 of Sharpe, and it
buys a book a reader can actually place orders for.

## Running it

Supply your own adjusted daily OHLCV with a `(date, symbol)` index and `O H L C
V` columns. No market data ships with this example.

```bash
python -m examples.starter_portfolio.book my_bars.parquet --start 2018-01-01
python -m examples.starter_portfolio.book my_bars.parquet --start 2018-01-01 --size 2
```

Bars before `--start` are used only to warm the moving averages; trading begins
in cash at `--start`.

ETF-only is the default path and needs eight symbols: `SPY EFA IEF VNQ DBC QQQ
GLD IBIT`. To switch sleeve 2 on, add a `pit_member` boolean column that is
true exactly on the sessions a stock really was an index member, plus bars for
`SPY`. Any symbol marked `pit_member` that is not one of the eight ETFs is
picked up as a stock candidate.

```python
from examples.starter_portfolio import book
from photontest.engine.run import run_backtest

strategies = book.create_strategies(stock_symbols, size=2.0)   # [] for ETF-only
data = book.prepare_data(bars, stock_symbols=stock_symbols)
options = book.engine_options(bars, size=2.0, gross_cap=1.5)
result = run_backtest(strategies, data, 1_000_000, options)[-1]
```

## What this example will not do for you

- **It will not invent data.** A sleeve whose instrument you did not supply is
  not built, and its weight holds cash rather than being shared out among the
  sleeves that happened to work.
- **The crypto sleeve has almost no history.** IBIT's first bar is 2024-01-11,
  so its first valid 200-day signal is around 2024-10-25. Earlier bitcoin prices
  are deliberately not spliced in: no spot bitcoin ETF existed to trade.
- **The stock sleeve is only as point-in-time as your membership data.** Vendor
  price stores routinely lack bars for companies that went bankrupt, and those
  are exactly the names a backtest needs in order to be honest. Check your
  coverage year by year before believing any number this sleeve produces.
- **It is not a Nasdaq-100 system.** Point-in-time Nasdaq-100 membership is hard
  to obtain; sleeve 2 is written against whatever membership column you supply.

## Engine note

Sleeve 5 is a target-weight sleeve that reads its weights from a data column. On
a panel with a symbol whose history starts or ends inside the panel (single
stocks, a newly listed ETF), the column has no value outside the symbol's own
rows, so the sleeve makes no decision there and holds; the Rust core runs it. A
target formula with a clock or cross-sectional read on such a symbol is still
refused by the Rust core (*"... on the partial data range of X is not supported
yet"*) and falls to the Python core.

The Rust core also refuses leverage under its default sequential selector
(*"sequential selector with leverage or max_new_entries is not supported yet"*),
so `engine_options` asks for `selector_mode: "realtest"` whenever the gross cap
is above 100 %. The two selectors were checked against each other on the same
book and agreed to the second decimal place on every window.

## Honest framing

This is educational backtest evidence. It is not advice, not a deployment
decision, and not a claim about live execution. The sleeves were chosen by an
author who had already read the shipped examples' published results, so the
selection is informed, not blind; treat any single sleeve's Sharpe with a
healthy haircut for that.
