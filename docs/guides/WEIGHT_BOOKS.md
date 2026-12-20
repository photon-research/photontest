# Weight books

Status: the Rust core only (`core="rust_only"`): backtests and Orders runs; live and paper trading through the close
route with `portfolio_options.core: rust` (see `docs/reference/TARGET_POSITION_MODE.md`, "Target owners at the
close"); previews refuse a weights sleeve by name. See [section 6](#6-limits-in-this-release) for the other limits.

A *weights book* is a sleeve whose rules say how much of the account each symbol should hold, as a fraction of
equity, instead of when to enter and exit. You write small pure Python functions that return weights; PhotonTest
adds them up, applies your risk overlays, and a target strategy trades the difference at each open and each close.
The weights sleeve runs beside ordinary rule sleeves on one account.

The example files are in the source checkout under `examples/weight_books/`:

| File | What it is |
|---|---|
| `sample_book.py` | the book: three textbook sleeves in three slots, a hedge and an interval cap |
| `make_sample_data.py` | made-up daily bars (an index and eight stocks); run it to write `weight_book_demo.csv` |
| `run_sample_book.py` | runs the book beside a rules sleeve from Python and prints its fills and turnover |
| `sample_book.rts` | the same run as a script |

The book is a teaching example on made-up data, not a recommended strategy.

## 1. Leaves: functions that return weights

```python
def trend(bars, lookback=60):
    up = bars.C > bars.C.rolling(lookback, min_periods=lookback // 2).mean()
    return up.astype(float).div(up.sum(axis=1).clip(lower=1), axis=0)
```

A leaf is `fn(bars, **params) -> DataFrame`: one row per date, one column per symbol, each value a fraction of
equity (0.25 = 25 %, negative = short). `bars` is the same object a column function gets (`bars.O`, `bars.C`, ...,
and `bars["Name"]` for a declared input; see `COLUMNS_AND_LEARN.md`).

Row t holds the weights **decided on data up to the close of t**. When they are held depends on the slot (below).
A missing value counts as 0 (no position). Use only rows up to t: the look-ahead checks run on every output of the
book the run reads (the sleeve's, and its trackers') and stop the run on a leak.

## 2. Nodes, slots and the book

```python
from photontest import tree as t

BOOK = t.column(t.book(
    t.node("trend", t.leaf(trend, warmup=60, lookback=60), slot="close_to_close", weight=0.6,
           overlays=[t.vol_target(0.10, lookback=20)]),
    t.node("day", t.leaf(day_reversal, warmup=1, top=2), slot="day", weight=0.3),
    t.node("night", t.leaf(overnight_strength, top=2), slot="overnight", weight=0.3),
    event_overlays=[t.hedge("IDX", lookback=60), t.interval_cap(overnight=1.0, day=1.2)],
))
```

- **`t.leaf(fn, warmup=..., inputs=..., full_history=..., **params)`**: a leaf and its parameters. `warmup` is the
  number of each symbol's own bars before its weights are stable (a number, or a function of the leaf's
  parameters); before that the leaf's weight for the symbol is 0.
- **`t.node(name, *children, slot=..., weight=..., combine=..., overlays=...)`**: combines its children (leaves or
  nodes). Node names are letters and digits joined by single underscores, unique in the book.
- **Slots**, each decided at the close of row t:

  | Slot | Held |
  |---|---|
  | `close_to_close` | from the close of t to the close of t+1, and on |
  | `overnight` | from the close of t to the open of t+1 |
  | `day` | from the open of t+1 to the close of t+1 |

  Set the slot on a subtree's root; the nodes below inherit it. A node whose children have different slots is an
  error; only the book adds slots together.
- **`t.book(*nodes, event_overlays=...)`**: adds its nodes up by slot (each times its weight), then applies the
  event overlays.
- **`t.column(book)`** makes the book a column function (`@pt.column`). Put it in a module you trust, like any
  column (`PHOTONTEST_TRUSTED_COLUMN_MODULES` or the `photontest.columns` entry points).

### Combiners

- `t.weighted_sum` (default): each child times its weight, added up.
- `t.priority(budget)`: the children are tiers in order, sharing a gross `budget`. Each child is first multiplied by
  its weight. On each date tier i's gross g is the sum of its absolute weights; its scale is
  min(1, remaining / g) (1 when g = 0), applied to the whole tier; the remaining budget drops by the scaled gross.
  The result is the sum of the scaled tiers, so opposite signs net.
- Your own: any pure `fn(children, weights, **params) -> DataFrame`.

### Node overlays

An overlay `fn(weights, returns, bars, **params) -> DataFrame` changes a node's weights. `returns` is the node's
model return on each date: the sum over symbols of yesterday's weight times today's return in the node's slot
(close to close, previous close to open, or open to close), before costs. It is an input to the overlay only.

- `t.vol_target(target, lookback, max_scale=1)`: scale = target / the realized volatility of `returns` over
  `lookback` dates (annualized by the square root of 252), at most `max_scale`.
- `t.drawdown_brake(limit, floor, lookback=252, full_history=False)`: scale 1 with no drawdown of the node's
  model equity, falling linearly to `floor` at a drawdown of `limit` (and `floor` beyond). The peak is the highest
  equity of the last `lookback` dates (equity rebuilt inside that window), or with `full_history=True` the highest
  since the start. A model loss of 100 % or more is a full drawdown while it is in the window, or from then on with
  `full_history=True`.
- Your own: `t.overlay(fn, warmup=..., **params)`; `warmup` is the number of returns it needs (the return lag adds
  one bar on top).

### Event overlays

An event overlay `fn(slots, bars, **params) -> dict` sees all three slots at once, after the book adds them up.

- `t.hedge(symbol, lookback)`: for each slot, adds -sum of weight times beta on `symbol` (to any weight it already
  has there). Beta is the rolling covariance of each symbol's close-to-close returns with the hedge symbol's over
  `lookback` dates, divided by the hedge symbol's variance; the hedge symbol's own beta is 1, so a weight the book
  already has there is netted too and each slot ends at beta zero. Every beta is 0 until known. The hedge symbol's
  prices must be in the run's data.
- `t.interval_cap(overnight, day, margin=None)`: the overnight holding (close_to_close + overnight) needs at most
  `overnight` and the day holding (close_to_close + day) at most `day`, where the need is the sum of absolute
  weights times each symbol's `margin` rate (default 1: gross). One common scale multiplies every slot, so the cap
  never raises exposure anywhere; an interval with no holding does not constrain it. Put it after a hedge.

## 3. What the book outputs

`t.column(book)` has these outputs, per date and symbol:

- `book_close` = close_to_close + overnight: the target at the close;
- `book_open` = close_to_close + day: the target at the next open, but missing where it equals `book_close`.
  Missing means *no decision*: the position is held through the open unchanged (repeating a weight would re-size it
  at the open's prices);
- `<node>_open` and `<node>_close` for each node standing alone (its own weights after its own overlays, before its
  parent's weight, the priority budget and the event overlays), for trackers;
- a symbol with no bar on a date is missing in every output (no decision there).

Warm-ups are per output: along each path from a leaf, the leaf's warm-up plus each overlay's (and one bar for the
return lag of each node overlay); the largest path wins. A short node is not held back by a long one.

### Parameters

Every leaf, combiner and overlay parameter is a parameter of the column, with the book's value as its default:

| Part | Name |
|---|---|
| a leaf or combiner of node `trend` | `trend__lookback` |
| an overlay of node `trend` | `trend__vol_target__target` |
| an event overlay | `hedge__lookback`, `interval_cap__day` |

Pass them like any column parameter, so `-optimize`, `sweep_script` and MCP can vary them:
`Column("sample_book:SAMPLE_BOOK", out = "book_close", trend__lookback = 80)`. MCP `list_columns` lists them.

## 4. The sleeve

```python
import photontest as pt

strategies, columns = pt.weights("Core", "sample_book:SAMPLE_BOOK")
result = pt.run_backtest_advanced_fast(strategies + [rules], data, initial_capital=1_000_000,
                                       options={"core": "rust_only", "feature_providers": columns})
```

`pt.weights(name, column, *, trackers=False, **params)` returns:

- `strategies`: the owner, a target strategy (`qty_type="weight"`) whose `target_events` read the book's
  `book_open` and `book_close`; with `trackers=True` also one tracker strategy per node (`<name>_<node>`, reading
  `<node>_open` and `<node>_close`). Each tracker trades its node's weights on its own analytic book: it never moves
  the account's cash, caps or fills, so the account's results are the same with trackers on or off;
- `columns`: the column specs to put in `options["feature_providers"]`, named `<name>_<output>`.

`**params` are the column's parameters (above); every column spec gets the same ones, so the open and close targets
come from the same book. The owner trades, at each open and each close, the difference between its position and
that event's target, as one net order per symbol. The open target is sized from the book at the previous close, the
close target from the book at this close. Costs, financing, caps and the allocator work as for any target strategy
(`docs/reference/TARGET_POSITION_MODE.md`, "Event-timed targets"). The fills are in the result's `target` payload
(`external_fills`, with `decision_bar` and `event` on each decision); `get_rts_run(part="strategies")` gives each
strategy's metrics.

### In a script

A `DynamicSizing: True` strategy with the two PhotonTest fields `TargetNextOpen:` and `TargetThisClose:` (both or
neither) is the same sleeve; `QtyType: Weight` reads the targets as fractions (0.25 = 25 %):

```
Data:
    CoreOpen: Column("sample_book:SAMPLE_BOOK", out = "book_open", trend__lookback = 60)
    CoreClose: Column("sample_book:SAMPLE_BOOK", out = "book_close", trend__lookback = 60)

Strategy: Core
    DynamicSizing: True
    QtyType: Weight
    TargetNextOpen: CoreOpen
    TargetThisClose: CoreClose
```

`Quantity`, `EntryTime` and `ExitTime` are not used with the two target fields and are refused if given. Give both
`Column(...)` items the same parameters: the book is computed once for them, and both targets then come from one
book.

## 5. Checks

The book is one column function, so it gets the look-ahead checks of every column (`COLUMNS_AND_LEARN.md`
section 6), computed once for all the outputs the run reads: a leaf that reads a later bar, or a day weight that reads the open it
trades at, stops the run and names the output. A part declared `full_history` (a drawdown from the highest equity
since the start) skips only the short-history check, only for the outputs that depend on it; the run's notes name
them. The checks sample a few dates, so a leak on other dates can pass.

## 6. Limits in this release

- The Rust core only: backtests, Orders runs, and live and paper trading through the close route with
  `portfolio_options.core: rust`; previews refuse event-timed targets by name. Open flips of target owners (the new
  side at the open) are not supported live yet.
- Supported on the Rust core: node trackers (`trackers=True`); symbols that list late or stop trading inside the test
  (outside a symbol's own rows its weight is missing, which is no decision: the position is held); and a universe
  membership column (`is_in_universe`): outside the universe the sleeve may reduce or close a symbol but not open or
  add to it.
- Refused by name on the Rust core: a StatsGroup with caps over a rules sleeve and a weights sleeve together; a
  StatsGroup with caps over a tracker (a tracker's own group cap); `MaxNewPositions` on a StatsGroup with a weights
  sleeve; a membership column beside a rules (order-mode) strategy.
- The overlay library is the four methods above; more follow.
