# Weight book recipes

Four sizing rules that are not blocks of their own, because each is a few lines and the right form depends on you, and
[a script that trades at clock times without a book](#clock-times-without-a-book), and
[a leaf that holds only members of an index](#only-members-of-an-index). Each sizing rule
is a *node overlay*, `fn(weights, returns, bars, **params) -> DataFrame`: `weights` are the node's weights (row t is
decided at the close of t), `returns` its model return on each date. `t.overlay(fn, warmup=...)` turns the function
into a block, and `warmup` is the number of returns it needs first. Start with the [guide](WEIGHT_BOOKS.md).

```python
from photontest import tree as t
```

## Kelly sizing

Scale = a fraction of mean / variance of the node's recent returns, between 0 and `max_scale`. Estimated means are
noisy and full Kelly bets on that noise: keep the fraction low, and compare with a plain `t.vol_target` first.

```python
def kelly(weights, returns, bars, fraction=0.25, lookback=252, max_scale=1.0):
    window = returns.rolling(lookback)
    return weights.mul((fraction * window.mean() / window.var()).clip(0.0, max_scale), axis=0)


KELLY = t.overlay(kelly, warmup=lambda lookback=252: lookback, fraction=0.25)
```

## Rolling Sharpe weight

Scale = the node's rolling annual Sharpe ratio over a target, between 0 and 1: a node that stopped working fades out.
Put it on each node you want to compare. It follows past performance, so it easily overfits.

```python
def sharpe_weight(weights, returns, bars, target=1.0, lookback=252):
    window = returns.rolling(lookback)
    sharpe = window.mean() / window.std() * 252 ** 0.5
    return weights.mul((sharpe / target).clip(0.0, 1.0), axis=0)


SHARPE = t.overlay(sharpe_weight, warmup=lambda lookback=252: lookback, target=1.0)
```

## Value-at-risk cap

Scale the node down where its daily loss at the given probability, measured over the last `lookback` returns, is above
`limit` (0.02: 2 % of equity). For a limit on volatility instead, use `t.vol_target`.

```python
def var_cap(weights, returns, bars, limit=0.02, probability=0.05, lookback=252):
    loss = -returns.rolling(lookback).quantile(probability)
    return weights.mul((limit / loss.where(loss > limit)).fillna(1.0), axis=0)


VAR = t.overlay(var_cap, warmup=lambda lookback=252: lookback, limit=0.02)
```

## Beta target

Hold as much of `symbol` as brings the node's beta to `target`. For beta 0 over the whole book, use the event overlay
`t.hedge(symbol, lookback=...)`.

```python
def beta_target(weights, returns, bars, symbol="SPY", target=0.5, lookback=120):
    moves = bars.C.pct_change(fill_method=None)
    beta = moves.rolling(lookback).cov(moves[symbol]).div(moves[symbol].rolling(lookback).var(), axis=0).fillna(0.0)
    out = weights.copy()
    out[symbol] += target - (weights * beta).sum(axis=1)
    return out


BETA = t.overlay(beta_target, warmup=lambda lookback=120: lookback, symbol="SPY", target=0.5)
```

## Use one

```python
def trend(bars, lookback=60):
    up = bars.C > bars.C.rolling(lookback).mean()
    return up.astype(float).div(up.sum(axis=1).clip(lower=1), axis=0)


book = t.book(t.node("trend", t.leaf(trend, lookback=60, warmup=60), slot="close_to_close", overlays=[VAR, BETA]))
```

Run it once with `options={"check_columns": True}`: the look-ahead check covers your own overlays too. In a script, the
blocks above are `Block("my_blocks:VAR", limit = 0.03)` in a Node's `Overlays:`, from a module you trust.

## Only members of an index

When your data has the column `is_in_universe` (1 on the days a stock is in the index), the account buys no other stock,
but the book does not know: it goes on asking for one that left. What it holds of that stock is not increased, and it is
sold only as far as the book's own weight falls. Let the leaf read the column, so the weight becomes 0 and the money goes
to the others:

```python
def members(bars):
    """Equal weights in the members of the day."""
    inside = bars["is_in_universe"] > 0
    return inside.astype(float).div(inside.sum(axis=1).clip(lower=1), axis=0)


INDEX = t.book(t.node("index", t.leaf(members, warmup=1, inputs=("is_in_universe",)), slot="close_to_close"))
```

A rule that ranks does the same first: `bars.C.where(inside).pct_change(120, fill_method=None).rank(axis=1)`. In a run
without this, `pt.summary` names the first symbol the book asked for while it was outside.

## Clock times without a book

One formula that trades during the day needs no `Node:` and no Python. A `DynamicSizing` strategy decides on every bar,
and `nan` means *no decision, hold*, so the formula says `nan` outside its times:

```rts
Import:
    CSVFile: minutes.csv
    BarSize: 5m
    BarTimes: End
    SaveAs: minutes.rtd

Settings:
    DataFile: minutes.rtd
    BarSize: 5m
    Calendar: XNYS

Data:
    Deciding: BarTime >= 935 and BarTime <= 1115
    Weight: If(C > MA(C, 12), 0.3, 0)

Strategy: Opening
    DynamicSizing: True
    QtyType: Weight
    Quantity: If(BarTime >= 1120, 0, If(Deciding, Weight, nan))
    EntryTime: NextOpen
    ExitTime: NextOpen
```

- It holds 30 % of the account in each symbol above its 12-bar average, decides every 5 minutes from 09:35 to 11:15 and
  is out at 11:20. It fills at the next bar's open.
- `BarTime` is the time the bar is finished, so the numbers are the decision times. That holds for data that labels bars by
  their start (`BarTimes: Start`) too: the same script, the same numbers.
- `Daily(C)` is yesterday's close, and `Daily(x)` never reads today.
- Not done for you, and done by a [book](WEIGHT_BOOKS.md#a-part-that-trades-during-the-day): a flat time after an early
  close, a symbol without a bar at a decision time (it waits for the next window bar here), several parts with their own
  times, and the look-ahead check.
