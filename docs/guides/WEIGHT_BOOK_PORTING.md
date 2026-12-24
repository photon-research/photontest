# Move a weight book from another framework

You have a tree of weight strategies elsewhere: a long and a short group, sleeves inside each, a regime switch, a
volatility target, some parts monthly, some daily, and one that trades during the day. This page moves such a book, part by
part. The rules are textbook ones and the prices are made up, so the results mean nothing. The code runs from top to
bottom as it stands. New to weight books? Read the [guide](WEIGHT_BOOKS.md) first.

## What becomes what

| In your framework | Here | Your own function? |
|---|---|---|
| a strategy that returns a table of weights | `t.leaf(fn, ...)` | yes, the one you have |
| a group of strategies | `t.node("name", ...)`, nodes inside nodes | no |
| fixed weights | `weight=` on a leaf or a node | no |
| inverse volatility between strategies | `combine=t.inverse_vol(40)` on their node | no |
| a volatility target | `overlays=[t.vol_target(0.10, lookback=40)]` | no |
| monthly or weekly parts | `overlays=[t.rebalance("month_end")]` and the run option `calendar` | no |
| a regime switch | `t.overlay(fn, ...)` | **yes**: no block does it, it is four lines |
| weights from correlations (minimum variance, risk parity with covariances) | your own `combine=` function | **yes** |
| a part that trades during the day | a second book, on minute bars | the rule only |

**Check the dates of your weights first.** Here row t is what to hold *after* the close of t, decided on data up to that
close. When your functions return weights already moved one day later, take that shift out, or every part trades a day
late.

## The strategies

Four leaves. The long ones return positive weights, the short ones negative weights.

```python
import numpy as np
import photontest as pt
from photontest import tree as t
from photontest.data_sources.public_demo import daily_demo, intraday_demo


def leaders(bars, lookback=60):
    """Long the two strongest symbols."""
    return (bars.C.pct_change(lookback, fill_method=None).rank(axis=1, ascending=False) <= 2) * 0.5


def dips(bars, lookback=10):
    """Long what is below its short average."""
    return (bars.C < bars.C.rolling(lookback).mean()) / 3


def laggard(bars, lookback=60):
    """Short the weakest symbol."""
    return (bars.C.pct_change(lookback, fill_method=None).rank(axis=1) <= 1) * -0.5


def spikes(bars, lookback=10):
    """Short what is above its short average."""
    return (bars.C > bars.C.rolling(lookback).mean()) / -3
```

## The regime switch: your own function

A node overlay gets the node's weights and gives them back changed. This one multiplies them by one number while the
index is above its average and by another while it is not. `warmup` says how many bars it needs first.

```python
def regime(weights, returns, bars, symbol="SPY", lookback=50, above=1.0, below=0.0):
    up = bars.C[symbol] > bars.C[symbol].rolling(lookback).mean()
    return weights.mul(np.where(up, above, below), axis=0)


def switch(above, below):
    return t.overlay(regime, warmup=lambda lookback=50: lookback, above=above, below=below)
```

## The book

```python
MONTHLY = [t.rebalance("month_end")]

BOOK = t.book(
    t.node("core",
           t.node("longs",
                  t.node("leaders", t.leaf(leaders, warmup=61), overlays=MONTHLY),
                  t.node("dips", t.leaf(dips, warmup=10)),
                  combine=t.inverse_vol(40), overlays=[switch(above=1.0, below=0.3)]),
           t.node("shorts",
                  t.node("laggard", t.leaf(laggard, warmup=61), overlays=MONTHLY),
                  t.node("spikes", t.leaf(spikes, warmup=10)),
                  weight=0.5, combine=t.inverse_vol(40), overlays=[switch(above=0.0, below=1.0)]),
           slot="close_to_close", overlays=[t.vol_target(0.10, lookback=40)]),
)

data = daily_demo("2021-01-04", "2023-12-29")   # made-up prices, with rows on holidays: the run drops them and says so
core = pt.weights("Core", BOOK, trackers=True)
options = {"calendar": "XNYS", "check_columns": True, "fee_model": "commission", "commission_rate": 5.0,
           "target_policy": {"drift_band": 0.02}}
result = pt.run_backtest_advanced_fast(core, data, initial_capital=1_000_000, options=options)
print(pt.summary(result))
print(pt.latest_weights(core, data, {"calendar": "XNYS"}))   # compare these with your framework's, on the same date
```

It works from the inside out: the leaves, the monthly dates, the shares between the two sleeves of a group, the group's
switch, the sum of both groups, the volatility target. Compare the parts in that order too: `trackers=True` adds one
result row per node (`Core_leaders`, `Core_longs`, ...), each traded alone.

Four things to know:

- **`inverse_vol` looks at each part alone.** It ignores how the parts move together. Two parts that hold much the same get
  a share each, so together they carry more risk than their two shares say, and a part that offsets the others gets no
  credit for it. To use correlations, write the combiner yourself: `fn(children, weights, bars)` gets each part's
  weight table and returns the blended one ([reference](../reference/WEIGHT_BOOKS_REFERENCE.md#combiners)).
- **`vol_target` does see it**, because it measures the past returns of the combined holdings. It reacts late, after the
  volatility has changed, and by default it only scales down.
- **`inverse_vol` divides one node among its parts**: the shares add up to 1. Here it runs inside each group, and the 0.5 of
  the short group is set by hand.
- **The monthly parts choose their symbols monthly, but their size still moves daily**, since the shares, the switch and
  the target above them are daily. `drift_band` leaves small changes alone. For a book that trades on month ends only,
  put `t.rebalance` last on `core` instead.

## The part that trades during the day

Daily and minute parts do not mix in one book. The part gets its own book, on minute bars, with clock times:

```python
def gap(bars, size=0.1):
    """Long what opened below yesterday's close, short what opened above it."""
    opened = bars.O.groupby(bars.O.index.normalize()).transform("first")
    close = bars.tf("1d", lambda day: day.C)
    return (opened < close) * size - (opened > close) * size


GAP = t.node("gap", t.leaf(gap, warmup=2 * 78), slot=t.times("09:35", flat="11:20"))   # 78 five-minute bars a day
minute_options = {"timeframe": "5m", "calendar": "XNYS", "bar_label": "start", "check_columns": True}
minutes = intraday_demo("2023-10-02", "2023-12-29")
alone = pt.run_backtest_advanced_fast(pt.weights("Gap", t.book(GAP)), minutes, initial_capital=1_000_000,
                                      options=minute_options)
print(pt.summary(alone))
```

A book on minute bars **refuses by name** the blocks that count days or read prices: `t.vol_target`, `t.inverse_vol`,
`t.rebalance`, `t.hedge`, `t.interval_cap`, the drawdown blocks and the others, and any overlay of your own, such as
`regime` above. What works: `t.weighted_sum`, `t.priority`, a combiner of your own that does not read `bars`,
`t.gross_cap`, `t.scale`, `t.weekday_scale`, `t.symbol_caps` and `t.pair_netting`. Do the rest inside the leaf.

**Both on one account.** That last sentence is also the way to join them. One leaf runs the whole daily book on the
finished days and gives its weights, and the minute book trades them once a day:

```python
def daily_book(bars):
    return bars.tf("1d", lambda days: t.column(BOOK)(days)["book_close"])


both = t.book(t.node("daily", t.leaf(daily_book, warmup=230 * 78), slot=t.times("09:35"), weight=0.7), GAP)
minutes = intraday_demo("2021-07-01", "2023-12-29")
joined = pt.run_backtest_advanced_fast(pt.weights("Both", both, trackers=True), minutes, initial_capital=1_000_000,
                                       options=minute_options)
print(pt.summary(joined))
```

- The daily part now decides on *yesterday's* close and trades at 09:35, not at the close: compare it with the daily run
  before you rely on it.
- This works for a daily book whose nodes are all `close_to_close`, and it needs minute bars for the daily part's whole
  warm-up (here 230 days).
- The two weights add up to at most 1 (0.7 and 3 x 0.1). An account without leverage scales down the buys of a book that
  asks for more.

## What can trade on paper today

Live and paper trading need PhotonLive Pro, a separate product.

| Part | Paper |
|---|---|
| the daily `BOOK`, with its groups, own functions, monthly parts and volatility target | yes, at the open and close auctions ([setup](WEIGHT_BOOKS.md#trade-it-live-or-on-paper)) |
| `GAP`, and `both` | no: a book with clock times is refused when you enable it. Backtest only |

For paper, put the functions and `BOOK` in a module, return `pt.weights("Core", "my_book:BOOK")` from it, and repeat
`calendar: XNYS` and the `target_policy` under the deployment's `portfolio_options`. Without the calendar the month ends
fall on other days than in your backtest.
