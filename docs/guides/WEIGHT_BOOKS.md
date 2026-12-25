# Weight books

A weights book says **how much** of the account each symbol should hold, instead of when to enter and exit. You write
small functions that return weights; PhotonTest blends them, applies your risk overlays and trades the difference at
each open and each close (or, on minute bars, at the times you name), on one account with your rule strategies.

Two words mean more than one thing here:

| Word | Where | What it means |
|---|---|---|
| **weight** | in the table a function returns | the part of the account in one symbol: 0.25 is 25 %, -0.25 is 25 % short |
| | `weight=0.7` on a part | a factor on everything the part holds when parts are added up; with `t.inverse_vol` its share of the *risk*; with `t.priority` a factor before the budget is shared out |
| | `pt.weights(..., weight=0.6)` | the part of the account the whole book trades, applied last, after the caps inside the book; a tracker ignores it |
| **rebalance** | without a `t.rebalance` block | small orders go out every day: the book gives a target for every day, and prices move the holdings away from it |
| | `t.rebalance("month_end")` | new weights are *chosen* at month ends only and the shares are held in between. Small corrections can still go out on other days, and an order that was missed is put right the next day |

## Which one do I need?

| You have | Use |
|---|---|
| a table of weights (dates x symbols) | `pt.backtest_weights(weights, prices, costs=5)` |
| one formula for the weight | a [target strategy](../reference/TARGET_POSITION_MODE.md) (`position_mode="target"`, or `DynamicSizing: True` in a script) |
| several ideas to blend, or holdings only overnight or only by day | a weights book, this page |
| weights that change during the day, on minute bars | a weights book with [clock times](#a-part-that-trades-during-the-day); for one formula, a [plain script](WEIGHT_BOOK_RECIPES.md#clock-times-without-a-book) |
| a weight book in another framework | [move it part by part](WEIGHT_BOOK_PORTING.md) |
| rules and weights on one account | both in one run: `[core, dip]` below; more in [Portfolio books](PORTFOLIO_BOOKS.md) |

```python
import pandas as pd
import photontest as pt
from photontest import tree as t
from photontest.data_sources.public_demo import daily_demo

data = daily_demo("2019-01-01", "2023-12-29")  # made-up prices of SPY, QQQ and IWM: the results mean nothing
prices = data["C"].unstack()                   # closes, dates x symbols
thirds = pd.DataFrame(1 / 3, index=prices.index, columns=prices.columns)
print(pt.summary(pt.backtest_weights(thirds, prices, costs=5)))  # 5 basis points per side
```

In this table a row dated t is decided at the close of t and traded at the next open; a missing row keeps the position.
The code on this page runs from top to bottom as it stands. Your own `data` is a frame with a `(date, symbol)` index and
`O, H, L, C, V` columns, the prices split-adjusted.

## A book in four steps

**1. Write the functions.** Each gets `bars` (`bars.C` is a table, dates x symbols) and returns a table of weights,
fractions of equity. Row t may use data up to the close of t.

```python
def trend(bars, lookback=60):
    """Equal weights in the symbols above their average."""
    up = bars.C > bars.C.rolling(lookback).mean()
    return up.astype(float).div(up.sum(axis=1).clip(lower=1), axis=0)


def strong_close(bars, top=2):
    """The symbols that closed nearest their high."""
    place = (bars.C - bars.L) / (bars.H - bars.L)
    return (place.rank(axis=1, ascending=False) <= top).astype(float) / top
```

**2. Blend them.** A node has a slot (when its weights are held, [the table below](#which-slot)), a weight and overlays.
`warmup` is the number of bars a function needs first.

```python
book = t.book(
    t.node("trend", t.leaf(trend, lookback=60, warmup=60), slot="close_to_close", weight=0.7,
           overlays=[t.vol_target(0.10, lookback=20)]),
    t.node("night", t.leaf(strong_close, top=2), slot="overnight", weight=0.3),
)
```

**3. Run it**, alone or beside rules. Here one account is split 60 / 40 with a sleeve that buys dips with limit orders:

```python
core = pt.weights("Core", book, weight=0.6, trackers=True)  # 60 % of the account; trackers: each node too
dip = pt.AdvancedStrategy(name="Dip", side="long", entry_setup="C < MA(C, 20) and C > MA(C, 200)",
                          entry_limit="C * 0.99", exit_rule="bars_held >= 5", max_positions=2,
                          qty_type="percent", quantity=0.4 / 2)  # 40 % of the account in two positions
result = pt.run_backtest_advanced_fast([core, dip], data, initial_capital=1_000_000)
print(pt.summary(result))
```

`pt.summary(result)` prints one line per strategy, and per node with `trackers=True`, then the whole account. A tracker
(`Core_trend`) is that node traded alone, before its weight in the book. Both strategies size from the whole account, their
profits add up to its own, and what one of them does not use stays in cash.

The book trades once its longest warm-up is over, and the summary says so when that takes a while: `first trade
2011-05-04: the account waits 336 bars for it`. A Python run's yearly return and Sharpe count those idle bars; a
script's count from the first trade, so the same book shows a little more there. Trades and profit are the same.

`result` holds the same rows as a list; a book alone without `trackers` gives one dict. A weights book has fills, not
trades: `result[0]["target"]["metrics"]["fill_count"]`.

**4. See what to hold next**, as fractions of the account, after the last close and after the next open. The same number
twice means held through the open, 0 means flat, missing means the symbol has no bar that day. (A `next_open` book has the
one column `next_open`.)

```python
print(pt.latest_weights(core, data))
```

An account that starts empty trades at the next open only the symbols whose two numbers differ, and buys the others at
that day's close.

## Which slot?

Every slot reads the close of day t. **New here? Take `next_open`: you decide in the evening and trade the next morning.**
Take `close_to_close` only with a broker that has an auction at the close.

| Slot | Decided | Traded | Held until | Live |
|---|---|---|---|---|
| `next_open` | after the close of t | at the open of t+1 | the open after that, and on | not yet |
| `close_to_close` | at the close of t | at that same close | the next close, and on | yes |
| `overnight` | at the close of t | at that same close | the open of t+1 | yes |
| `day` | after the close of t | at the open of t+1 | the close of t+1 | yes |

`next_open` is the timing of `pt.backtest_weights`. All parts of a book use it or none does; the other three can
stand side by side. One table of weights gives different results by slot, so `pt.summary` names the slots of a run.

```python
evening = t.book(t.node("trend", t.leaf(trend, lookback=60, warmup=60), slot="next_open"))
print(pt.summary(pt.run_backtest_advanced_fast(pt.weights("Evening", evening), data, initial_capital=1_000_000)))
```

It works on weekly, monthly and hourly bars, for crypto and for futures too, because it needs no auction: each bar decides
and the next bar's open trades. `examples/weight_books/next_open_book.py` and `next_open_book.rts` are a complete book.

## Before you trust the result

- **A backtest decides on the final close.** What the book trades at the close (`close_to_close`, and the buys of
  `overnight`) fills at that same close; what it trades at the open (the buys of `day`, the sales of `overnight`) fills at
  the next open. Nobody can do the first exactly: live, the book decides its trades at the close some minutes earlier, on
  the unfinished bar, so a rule that turns on the last cents trades a little differently. `pt.summary` repeats this. (A
  `next_open` book and a table in `pt.backtest_weights` trade at the next open only, so they are free of this.)
- **Leverage: only the longs less the shorts are limited**, to 100 % of the account by default. 150 % long alone is cut
  to 100 %, but 150 % long with 150 % short runs as asked, at 300 % added up, and `pt.summary` says so. To cap the sum
  use `event_overlays=[t.interval_cap(overnight=1, day=1)]`: one factor scales the whole book. An account cap
  (`max_gross_exposure`) fills one symbol after the other instead and can leave one side out
  ([why](../reference/TARGET_POSITION_MODE.md#policy-and-constraints)).
- **Check for look-ahead once**: `options={"check_columns": True}` on the run, or `--check-columns` with
  `photontest -test`. It re-runs the book on cut and changed data. A book that reads the future stops with the name of the
  first node that does; else the summary says "look-ahead check passed". It is off by default, and the summary says so.
- **`t.vol_target` counts 252 bars a year**, which is right for daily stocks. On other data say how many rows a year has:
  `t.vol_target(0.10, 60, bars_per_year=365)` for crypto days, 52 for weeks, 1764 for hourly stock bars. `pt.summary` names
  the number when yours is missing.
- **Add costs**: `options={"fee_model": "commission", "commission_rate": 5.0}` (basis points per side). In a
  script, a line of the strategy: `Commission: 0.0005 * Shares * FillPrice` is the same 5 basis points of each fill.
- **Vary a number**: every parameter is `<node>__<name>`, and a part's weight is `<node>__weight`, for example
  `pt.weights("Core", book, trend__lookback=80, trend__vol_target__target=0.12, trend__weight=0.5)`.
- **Choose numbers on old data, test them on new data** (walk-forward). It takes a book written in Python, not yet a
  script's `Node:` sections:

  ```python
  from photontest.research.walk_forward import walk_forward_optimize

  tested = walk_forward_optimize(lambda numbers: (pt.weights("Core", book, **numbers), {}), data,
                                 {"trend__lookback": [40, 60, 80]}, objective="Sharpe")
  for window in tested.windows:  # the dates tested, and the numbers chosen on the dates before them
      print(window.oos_date_range, window.best_config)
  ```

- **Stocks that join and leave an index**: a book does not read the column `is_in_universe` by itself; its functions
  must ([recipe](WEIGHT_BOOK_RECIPES.md#only-members-of-an-index)).

## The same run in a script

A script reads its prices from a file:

```python
data.to_csv("daily.csv")
```

In the same folder, put `trend` and `strong_close` in `my_book.py`, after `import photontest as pt`, with
`@pt.column(warmup=60)` and `@pt.column` on the line above them, and this in `my_book.rts`. It writes the tree as `Node:`
sections, and each `Budget` gives a strategy its part of the account. (`Dip` starts later here: a script's `MA(C, 200)`
waits for 200 bars.)

```text
Settings:
    DataFile: daily.csv
    BarSize: Daily
    AccountSize: 1000000

Node: Trend
    Slot: CloseToClose
    Parts: Leaf("my_book:trend", lookback = 60)
    Overlays: VolTarget(target = 0.10, lookback = 20)

Node: Night
    Slot: Overnight
    Parts: Leaf("my_book:strong_close", top = 2)

Node: Core
    Parts: 0.7 * Trend, 0.3 * Night

Strategy: Core
    Weights: Core

Strategy: Dip
    Side: Long
    EntrySetup: C < MA(C, 20) and C > MA(C, 200)
    EntryLimit: C * 0.99
    ExitRule: BarsHeld >= 5
    MaxPositions: 2
    QtyType: Percent
    Quantity: 50

StatsGroup: WeightsPart
    Using: Core
    Budget: 60

StatsGroup: DipPart
    Using: Dip
    Budget: 40
```

In that folder, name the module as trusted, `export PHOTONTEST_TRUSTED_COLUMN_MODULES=my_book PYTHONPATH=$PWD`, and run it:
`photontest -test my_book.rts --core rust_only`. Every field is in
[RTS_LANGUAGE.md](../RTS_LANGUAGE.md#nodes-photontest); `examples/weight_books/sample_book.rts` is a longer script.

## A part that trades during the day

On minute bars a slot is made of clock times: when the part decides, and when it is flat again. Everything else stays
as above. This part decides at 09:35, then every 15 minutes until 11:15, and is out at 11:20:

```python
from photontest.data_sources.public_demo import intraday_demo

bars5 = intraday_demo("2024-02-20", "2024-03-28")       # made-up 5-minute bars of the same three symbols


def against_the_gap(bars, size=0.15):
    """Long what opened below yesterday's close, short what opened above it."""
    opened = bars.O.groupby(bars.O.index.normalize()).transform("first")
    close = bars.tf("1d", lambda day: day.C)            # the last finished day's close, on every row
    return (opened < close) * size - (opened > close) * size


opening = t.book(t.node("opening", t.leaf(against_the_gap, warmup=2 * 78),
                        slot=t.times("09:35", "every 15m 09:45-11:15", flat="11:20")))
day = pt.run_backtest_advanced_fast(pt.weights("Opening", opening), bars5, initial_capital=1_000_000,
                                    options={"timeframe": "5m", "calendar": "XNYS", "bar_label": "start",
                                             "check_columns": True})
print(pt.summary(day))
```

- **A time is a moment**, in the exchange's time. 09:35 reads the bars finished by 09:35 and fills at the next bar's open.
- **Between the times the shares are held**, overnight too when you leave `flat` out.
- **Each row of a leaf is one bar of the run**, and `bars.tf` gives it the last *finished* coarser bar. `warmup` counts the
  run's bars: 78 five-minute bars are one day.
- **The run needs three options:** `timeframe`, the size of its bars; `calendar`, the exchange; and `bar_label`, which end
  of its bar a timestamp in your data names (`"start"`: the 09:30 bar ends at 09:35).
- **It trades often**, so add costs. `"target_policy": {"drift_band": 0.05}` in the options leaves a position within 5 % of
  its target as it is.
- **All parts of one book trade at clock times, or none does**, and blocks that count days (volatility targets, hedges,
  rebalance dates) are refused by name. How to join a daily book and a timed part:
  [the porting page](WEIGHT_BOOK_PORTING.md#the-part-that-trades-during-the-day).
- **Backtests only for now**: live and paper refuse a book with times, and so does `pt.latest_weights`.

In a script the Node says `Slot: Times("09:35", "every 15m 09:45-11:15", flat = "11:20")`.
`examples/weight_books/opening_book.py` and `opening_book.rts` are this book with a second function, complete in both
forms. Every rule is in the [reference](../reference/WEIGHT_BOOKS_REFERENCE.md#decision-times-books-on-minute-bars).

## Common changes

| You want | Write |
|---|---|
| parts weighted by risk, not by hand | `t.node("core", a, b, slot=..., combine=t.inverse_vol(60))`; the parts share the node's one slot (an overnight and a close-to-close part get their weights by hand, in `t.book`) |
| trades at the end of the month or week only | `overlays=[..., t.rebalance("month_end")]`, last in the node, and the run option `calendar="XNYS"`, so that a holiday does not move the date into the next month. Several parts: under one node, with the rebalance on that node ([why](../reference/WEIGHT_BOOKS_REFERENCE.md#node-overlays)) |
| the whole book at 10 % volatility, whatever slots its parts have | `t.book(..., event_overlays=[t.vol_target(0.10, lookback=60)])` |
| a cap on gross, a hedge | `t.book(..., event_overlays=[t.hedge("SPY", lookback=60), t.interval_cap(overnight=1, day=1)])` |
| Kelly sizing, a rolling Sharpe weight, a VaR cap, a beta target | the [recipes](WEIGHT_BOOK_RECIPES.md) |
| to know what one part adds | run the book with that part at 0, `pt.weights("Core", book, trend__weight=0)`, and compare. `trend` then holds nothing; its share stays in cash, or goes to the others under `t.inverse_vol`. The book still starts only when `trend` would be ready, so both runs cover the same days. A tracker shows a part alone, not what it adds: after caps and other overlays the trackers do not add up to the book |
| fewer small trades | the run option `target_policy={"drift_band": 0.05}`: a position within 5 % of its target stays as it is |
| a whole script as one part | `t.script("Swing", "file.rts", weight=0.4)` |

Every block and parameter is in the [reference](../reference/WEIGHT_BOOKS_REFERENCE.md), and what is not supported in
[LIMITATIONS.md](../LIMITATIONS.md). `examples/weight_books/run_sample_book.py` is a complete runnable book.

## Trade it live or on paper

**Needs PhotonLive Pro**, a separate product. PhotonTest alone backtests a book and gives its next weights. Checklist:

1. Put the book in a module, say `my_book.py`, and return the sleeve by the book's name. The deployment keeps a copy of
   that module, so it must be able to find it; parameters set here are the ones that trade.

   ```python
   BOOK = t.book(t.node("trend", t.leaf(trend, lookback=60, warmup=60), slot="close_to_close"))


   def paper_book():
       return pt.weights("Core", "my_book:BOOK", trend__lookback=80)
   ```

2. On the daemon, put the module's folder on `PYTHONPATH` and trust it: `PHOTONTEST_TRUSTED_COLUMN_MODULES=my_book`.
3. A broker with opening and closing auctions: a PhotonOMS equities account (Alpaca keys for paper). **Not live or on
   paper:** a weights book of futures or crypto, on a broker connection without auction orders, or with clock times.
4. Your own data job: it writes one parquet file with the daily bars of every symbol after each close
   ([what it must look like](../reference/WEIGHT_BOOKS_REFERENCE.md#the-daily-panel-file)).
5. Copy `examples/weight_books/sample_book_paper.yaml`, set the paths, the account and
   `portfolio_path: "my_book:paper_book"`. The book's columns are not listed there.
6. `photontest-live start --config my_book.yaml`, then `photontest-live enable <deployment_id>`. It checks the book for
   look-ahead and names anything that is missing.

A script book goes live too: copy its tree into the module of step 1, once
([how](../reference/WEIGHT_BOOKS_REFERENCE.md#take-a-script-book-live)).

What trades at each event, when a limit order beside the book is cancelled, and what happens when a part fails:
[reference, section 8](../reference/WEIGHT_BOOKS_REFERENCE.md#8-live-and-paper).
