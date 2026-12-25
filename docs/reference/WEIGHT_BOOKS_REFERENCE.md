# Weight books: reference

Start with the one-page [guide](../guides/WEIGHT_BOOKS.md). This page is the full contract: leaves, nodes and blocks
(1, 2), outputs and parameters (3), the sleeve in Python and in a script (4), look-ahead checks (5), limits (6), speed
(7), live and paper trading (8). Ready-made code for four more sizing rules: [recipes](../guides/WEIGHT_BOOK_RECIPES.md).
Coming from another framework: [move a weight book](../guides/WEIGHT_BOOK_PORTING.md).

A *weights book* says how much of the account each symbol should hold, as a fraction of equity, instead of when to
enter and exit. Three words are used throughout: the **tree** is what you write (leaves, nodes, overlays), the
**sleeve** is the target strategy that trades it, and the **portfolio book** is the account with all its sleeves. It
runs on the Rust core, which a run picks by itself.

## 1. Leaves: functions that return weights

```python
@pt.column(warmup=lambda lookback=60: lookback)   # optional: its warm-up, and a script's Leaf(...) can name it
def trend(bars, lookback=60):
    up = bars.C > bars.C.rolling(lookback, min_periods=lookback // 2).mean()
    return up.astype(float).div(up.sum(axis=1).clip(lower=1), axis=0)
```

A leaf is `fn(bars, **params) -> DataFrame`: one row per date, one column per symbol, each value a fraction of
equity (0.25 = 25 %, negative = short). `bars` is the same object a column function gets (`bars.O`, `bars.C`, ...,
and `bars["Name"]` for a declared input; see `COLUMNS_AND_LEARN.md`).

A declared input may be a dated series that is not a symbol (a volatility index, a spread, a rate), with its own
history before the symbols: `t.leaf(fn, inputs=("VIX",))` and the run option `series: {"VIX": {"path": ...}}`. A
series measured before the open (`at: "open"`, for example a futures move at 09:10) sits on the row before its
date and may be read only by parts whose targets trade at that open (the `day` slot). The open-time test
stops a run in which a part carries it into a close target, in backtests too ([section 5](#5-checks)).
See "Dated series that are not symbols" in the [columns guide](../guides/COLUMNS_AND_LEARN.md). With
`stale: "missing"` a day whose value was not written by the decision time gives a missing weight, so that day's open
buys nothing. Live, the deployment's schedule key `pre_open_minutes` (5 to 60, default 15: 09:15) sets the open
event's time, which is the time the series is read as of; an entry too late for the opening auction is skipped
(`entry_missed`), never sent after the open. Example: `examples/weight_books/run_pre_open_book.py`.

Prices are split-adjusted. Leaves and blocks read them as they are, so on raw prices a split looks like a price move to
`t.rebalance`, `t.vol_target`, `t.hedge` and every other block. A run that applies a `split_ratio` column
(`corporate_action_policy`) with a split in it says so in its notes and in `pt.summary`.

Row t holds the weights **decided on data up to the close of t**. When they are held depends on the slot (below).
A missing value counts as 0 (no position); an infinite one (a division by zero) stops the run and names the part.
Use only rows up to t: the run option `check_columns=True` checks a backtest for look-ahead, and live and paper always
check ([section 5](#5-checks), [section 8](#8-live-and-paper)).

## 2. Nodes, slots and the book

```python
from photontest import tree as t

BOOK = t.book(
    t.node("trend", t.leaf(trend, lookback=60), slot="close_to_close", weight=0.6,
           overlays=[t.vol_target(0.10, lookback=20)]),
    t.node("day", t.leaf(day_reversal, top=2), slot="day", weight=0.3),
    t.node("night", t.leaf(overnight_strength, top=2), slot="overnight", weight=0.3),
    event_overlays=[t.hedge("IDX", lookback=60), t.interval_cap(overnight=1.0, day=1.2)],
)
```

- **`t.leaf(fn, weight=1, warmup=..., inputs=..., full_history=..., **params)`**: a leaf and its parameters.
  `weight` is the leaf's weight in its node, as `weight` is a child node's: the combiner gets it beside the leaf
  (so `weight` is not a leaf parameter name). `warmup` is the number of each symbol's own bars before its weights
  are stable (a number, or a function of the leaf's parameters); before that the leaf's weight for the symbol is 0.
  For a function marked `@pt.column(...)`, `warmup`, `inputs` and `full_history` left out come from its marks, as in a
  script's `Leaf(...)`.
- **`t.node(name, *children, slot=..., weight=..., combine=..., overlays=...)`**: combines its children (leaves or
  nodes). Node names are letters and digits joined by single underscores, unique in the book.
- **Slots**, each decided at the close of row t:

  | Slot | Held |
  |---|---|
  | `close_to_close` | from the close of t to the close of t+1, and on |
  | `overnight` | from the close of t to the open of t+1 |
  | `day` | from the open of t+1 to the close of t+1 |

  Set the slot on a subtree's root; the nodes below inherit it. A node whose children have different slots is an
  error; only the book adds slots together. These three are for daily bars; on finer bars a slot is made of
  [decision times](#decision-times-books-on-minute-bars) (`overnight` and `day` are refused there, since they would
  trade at every bar's open and close; `close_to_close` trades at every bar's close). A whole book can also trade at the
  [next open](#next-open-a-book-that-trades-at-the-open-alone) alone.
- **`t.book(*nodes, event_overlays=...)`**: adds its nodes up by slot (each times its weight), then applies the
  event overlays.
- Pass the book itself to `pt.weights` (section 4). A script and a live deployment read it by name,
  `"module:NAME"`, from a module you trust like any column's (`PHOTONTEST_TRUSTED_COLUMN_MODULES` or the
  `photontest.columns` entry points). `t.column(book)` gives the same book as a plain column function
  `fn(bars, **params) -> dict`, to call yourself.

### Next open: a book that trades at the open alone

`slot="next_open"` (in a script `Slot: NextOpen`): row t is decided on the final close of t, filled at the open of t+1 and
held until the open after that, and on. It is the timing of `pt.backtest_weights`. The same table gives the same run
only with the same share sizes and price precision: that function trades parts of a share and reads prices in full
precision, while a book trades whole shares unless the run sets `qty_lot_size` (`1e-8` for parts of a share). `examples/weight_books/next_open_book.py`, and `next_open_book.rts` as a script.

- *All parts or none.* The book has one event, the next open, so it cannot stand beside a part with another slot, with
  `t.times`, or beside a script part that runs as a model (it trades at closes too). `t.book` refuses such a mix and names
  both parts. A weights script joins it when all its Nodes are `NextOpen`.
- *Outputs.* `book_open` and `<node>_open` alone. The sleeve's owner and its trackers are ordinary `next_open` target
  strategies that read them. The same weight on the next day trades the drift, as in any target strategy: a
  `target_policy` `drift_band` or `t.rebalance` makes the book trade less.
- *The last bar's decision* has no next open in the data, so a backtest does not trade it. `pt.latest_weights` shows it in
  its one column, `next_open`, and `photontest -orders` as orders.
- *Look-ahead.* A backtest may read the final close here without an approximation, because the fill comes after it. The
  checks are the usual ones: a leaf that reads the next open is caught. A series known before the open (`at: "open"`) may
  be read.
- *Blocks.* All of them work. The model return on date t is the night into t on what was held over it (decided at t-2) plus
  the day on what the open of t bought (decided at t-1), each on shares counted at its own decision. An event overlay finds the book in `close_to_close`, since it is
  held over the night and the day; one that puts weights into `overnight` or `day` is refused by name.
- *Any bars.* Weekly, monthly and hourly bars, crypto and futures work the same way: each bar decides, the next bar's open
  trades. `t.rebalance` counts days, so it stays refused on bars finer than a day.
- *Backtests only for now.* Live and paper refuse it at activation and say so.

### Decision times: books on minute bars

A slot says when a part decides and when it is flat. On bars finer than a day you write both as clock times:

```python
def gap(bars):                                    # against the opening gap, from the first minute on
    opened = bars.O.groupby(bars.O.index.normalize()).transform("first")
    return np.sign(bars.tf("1d", lambda d: d.C) - opened).fillna(0) * 0.3

def trend(bars):                                  # on finished 5-minute bars
    return bars.tf("5m", lambda b: (b.C > b.C.rolling(12).mean()) * 0.4)

def band(bars, lookback=20):                      # on finished hours
    return bars.tf("1h", lambda h: (h.C > h.C.rolling(lookback).mean()) * 0.5)

OPENING = t.book(t.node("open_moves", t.leaf(gap), t.leaf(trend),
                        slot=t.times("09:31", "every 5m 09:35-11:15", flat="11:20")))
HOLDS = t.book(t.node("band", t.leaf(band), slot=t.times("every 1h 10:30-close")))   # no flat: held overnight

result = pt.run_backtest_advanced_fast(pt.weights("Open", OPENING), minute_bars, initial_capital=1_000_000,
                                       options={"calendar": "XNYS", "bar_label": "start"})
```

A complete one to run: `examples/weight_books/opening_book.py` (and `opening_book.rts`, the same book as a script).

The run needs its bars' `timeframe` (the data's `attrs`, or the option), the exchange `calendar` and `bar_label` (which
end of its bar a timestamp names); without them it stops and names what is missing.

**`t.times(*at, flat=None)`** is the slot. `at` holds clock times (`"09:31"`) and windows (`"every 5m 09:35-11:15"`, both
ends included; `"every 1h 10:30-close"` runs to the last one before the close), in the exchange's time. Steps are
PhotonTest's bar sizes (`5m`, `1h`).

- *A time is a moment.* It decides on the bars finished by then and fills at the next bar's open: on 1-minute bars
  09:31 reads the 09:30 bar and fills at the 09:31 bar's open. A time that is no bar's end is refused.
- *Each decision trades to the full target.* Between decisions nothing is said and the shares are held. Give a book that
  decides often `target_policy={"drift_band": 0.05}`, so a position close to its target is left alone.
- *A symbol acts on its first own bar that ends at or after the time*, the same day, before the flat time and the close.
  A missing minute or a late opening delays that symbol's decision and no other's, and it decides on what is known at
  that bar.
- *A decision expires like a day order.* When the run's next bar, whose open would fill it, starts only at or after the
  flat time or the close (every symbol lacks the bars in between), it places no order, not even an exit; the flat time or
  the next decision sets the position.
- *`flat`*: from that time until the next day's first decision the target is zero on every row, whatever the leaves say.
  A symbol without bars at the flat time is sold at its next bar; when that bar also decides its next entry, the book
  trades straight to the new target instead of selling first. Flat is at least 5 minutes before the close.
- *Half days*: times at or after the close are dropped, and flat moves to 5 minutes before the early close.
- *Several parts, each with its own times*: at each decision the book adds up what every part holds then, that is its
  last decision, or zero once it is flat. All parts trade to that sum.

**`bars.tf(size, fn, **params)`** gives, on every row of the run, `fn(coarser_bars, **params)` at the last `size` bar that
was finished when the row's own bar ended. `size` is `"5m"`, `"1h"`, ... or `"1d"`. `fn` is written like a leaf, so an
existing leaf runs on hours as `bars.tf("1h", trend, lookback=20)`, and `bars.tf` works in any `@pt.column` function.

- Coarser bars count from the session's open (and again after a lunch break); the last one ends at the close. `fn` never
  sees an unfinished one, nor one whose beginning the data lacks.
- A 5-minute rule reads yesterday the same way: `b.tf("1d", ...)` on the coarser bars.
- `"1d"` reads the run's daily input when it has one (`tf_data: {"1d": daily_frame}`, as `Daily()` does in a script), with
  its history before the first minute; a session that input lacks is missing, never an older day. Without it, days are
  built from the run's bars.
- A leaf's `warmup` counts the run's bars: 20 finished days on 1-minute bars are 21 * 390.

The outputs are `book_open` and `<node>_open` alone (there is no close event), and the sleeve's owner is an ordinary
`next_open` target strategy that reads `book_open`. The look-ahead check cuts and moves the bars at decisions, for up
to six of the book's clock times, also where the target is zero: it cuts the history there, and it moves every later
price far up for half of the symbols and far down for the others, each bar's open and close by its own amount, then
the other way round. A rule that reads a later bar, or compares two of them, changes in one of the two. An unfinished
coarser bar that a leaf builds itself is caught the same way. The short-history test covers the last session that
trades, so a warm-up that is too short shows.

In a script the slot is `Slot: Times("09:31", "every 5m 09:35-11:15", flat = "11:20")` and the strategy says
`Weights: OpenMoves`; `Settings` names the exchange (`Calendar: XNYS`) and `Import` the bars' label (`BarTimes: Start`):
[RTS_LANGUAGE.md, Decision times](../RTS_LANGUAGE.md#decision-times). A tree spec holds the slot as
`{"at": ["09:31", "every 5m 09:35-11:15"], "flat": "11:20"}`.

Not yet: live and paper (refused at activation), daily and minute parts in one book, script
parts, `pt.latest_weights`, and blocks that count days or read prices. What works is `t.weighted_sum`, `t.priority`, your own
combiner without `bars`, `t.gross_cap`, `t.scale`, `t.weekday_scale`, `t.symbol_caps` and `t.pair_netting`; the others are
refused by name.

### Combiners

- `t.weighted_sum` (default): each child times its weight, added up.
- `t.priority(budget, tiers=None)`: the children are tiers in order, sharing a gross `budget`. Each child is first
  multiplied by its weight. On each date tier i's gross g is the sum of its absolute weights; its scale is
  min(1, remaining / g) (1 when g = 0), applied to the whole tier; the remaining budget drops by the scaled gross.
  The result is the sum of the scaled tiers, so opposite signs net. `tiers` gives one number per child: children
  with the same number add up into one tier, and the tiers run from the highest number down (`tiers=[2, 1, 1]`:
  the first child first, then the other two together).
- `t.inverse_vol(vol_lookback=60)`: the parts weighted by risk (inverse volatility): the calmer a part, the larger
  its share. On each date a part's volatility is the sample standard deviation of the returns that what it holds
  *that day* would have made on each of the last `vol_lookback` dates (that day's included), in the node's slot. Its
  share is (part weight / volatility) divided by the sum of these over all parts, so the shares add up to 1 and a
  part's weight is its *risk budget*: weights 2 and 1 give the first part twice the volatility of the second. Size the
  whole with the node's own weight or a `vol_target`. Dates on which nothing the part holds has a return are left
  out, and at least half of `vol_lookback` must remain; a part that holds nothing, or whose volatility is not known
  yet, has no share and the others divide the whole. Correlations between the parts are not used. Like every combiner it
  works inside one node, so inside one slot: it cannot share risk between, say, an overnight and a close-to-close part.
- Your own: any pure `fn(children, weights, **params) -> DataFrame`. A combiner that names a `bars` parameter,
  `fn(children, weights, bars, **params)`, also gets the run's bars, as a leaf does (for a step that reads prices), and
  one that names `slot` the node's slot;
  make it with `t.overlay(fn, warmup=..., inputs=..., full_history=...)` to declare what it reads. Its warm-up adds
  to the path above it, and the look-ahead checks cover it like any part.

### Node overlays

An overlay `fn(weights, returns, bars, **params) -> DataFrame` changes a node's weights. `returns` is the node's
model return on each date, before costs: what the shares it holds in its slot earn (close to close, previous close to open,
or open to close), as a part of the equity at the close before. The shares are counted at the close they are decided at, as
the account counts them, so it is the return the node has on its own. A symbol without a bar (a halt, or a stock at the weekend in a run with
crypto) keeps its shares and earns the whole move on the day its price comes back; after five sessions without a bar it has been
closed, and earns nothing. It is an input to the overlay only. An
overlay that names a `slot` parameter also gets the node's slot.

- `t.rebalance(when)`: takes the node's weights on rebalance dates only and holds them in between. `when` is
  `"week_end"` (the last session of the week), `"month_end"` (the last session of the month) or a whole number `n`
  (every n sessions, counted from a fixed day in 1970, so the dates do not move with the start of the data). The weights
  are those decided at that date's close; before the first date the node holds nothing.
  - *Name the exchange.* The sessions are those of the run option `calendar` (`options={"calendar": "XNYS"}`, or
    `Calendar: XNYS` in a script's `Settings`; the same line in a deployment's `portfolio_options`). When Good Friday
    ends March, the book then trades on the Thursday. Without the option every weekday counts as a session: a holiday is
    seen only once it has passed, so the next session takes its place, here the Monday, in April. A warning names the
    last such date. Prices alone cannot do better: on the Thursday, live would not know that no Friday comes.
  - *A symbol without a bar on that date* takes the weight decided at its last bar, so it is not sold for the missing bar.
    After five sessions without one the run has closed its position, and it waits for the next date.
  - *Daily bars only.* The dates are days, so on finer bars the block is refused by name, also without decision times.
  - *Held means the shares stay.* In a `close_to_close` node the weights drift with the prices, as an untouched
    position does when the rest of the account is cash: w_i * g_i / (1 + s * sum of w_j * (g_j - 1)), with g the price
    over the price on the rebalance date and s the node's share of the account. s is the node's `weight` times those of
    the nodes above it that add their parts up (under any other combiner a weight counts as 1). So a node of weight 0.7
    on its own trades on its dates only, as `t.scale(0.7)` before the rebalance does. An `overnight` or `day` node
    trades at every open and close by nature; it repeats the weights. A `next_open` node keeps its shares like a
    `close_to_close` one, counted from the close it decided at. A gap at the open after the date leaves one correction on the day after: on made-up
    prices, a book that holds the strongest of three symbols and changes at month ends traded 5.8 % of the account a year
    off its dates, beside 1,744 % on them.
  - *What still trades in between.* The account moves with everything in it, and a weight is a share of the account.
    So costs leave a correction of a few shares, mostly the day after a rebalance, and a node beside other nodes or
    rules strategies is corrected a little every day. Two ways out: when several parts share their dates, put them
    with their weights under one node and `t.rebalance` last in *its* overlays; else the run option
    `target_policy={"drift_band": 0.02}` skips any change below 2 % of a position. The targets stay numbers on
    purpose: a start in mid-month, an order that did not fill or a missed event is put right at the next close, not at
    the next rebalance date.
  - Put `t.rebalance` last: an overlay after it, or one on a node above, changes the weights again on every date. A
    tracker trades its node at weight 1, so the tracker of a rebalanced node of another weight shows small daily
    corrections that the account does not make.
- `t.vol_target(target, lookback, max_scale=1, bars_per_year=252)`: scale = target / the realized volatility of `returns`
  over `lookback` dates (annualized by the square root of `bars_per_year`), at most `max_scale`. `bars_per_year` is the
  number of rows the run has in a year: 252 for stock days, 365 for crypto days (and for stocks in one run with crypto,
  whose weekends are rows too), 52 for weeks, 1764 for hourly stock bars (252 * 7). Without it the block counts 252, and
  where the data has another number one info line of the run names it. The run option `trading_days_per_year` does not
  change it. This is the one node overlay that may also stand in the book's `event_overlays`, for the
  whole book ([below](#event-overlays)).
- `t.drawdown_brake(limit, floor, lookback=252, full_history=False)`: scale 1 with no drawdown of the node's
  model equity, falling linearly to `floor` at a drawdown of `limit` (and `floor` beyond). The peak is the highest
  equity of the last `lookback` dates (equity rebuilt inside that window), or with `full_history=True` the highest
  since the start. `lookback` counts bars, a year of stock days by default (365 for crypto days). A model loss of 100 % or
  more is a full drawdown while it is in the window, or from then on with
  `full_history=True`.
- `t.gross_cap(limit)`: where the node's gross (the sum of absolute weights) is above `limit`, the row is scaled
  down to it. A capped sum is the default combiner followed by this overlay.
- `t.scale(factor)`: the node's weights times `factor`, at its place among the overlays. To size a node in its book, set
  its weight (`<node>__weight`, [parameters](#parameters)).
- `t.weekday_scale(factors)`: row t's weights times the factor of its weekday, `{"Fri": 0.9}` (days `Mon` to `Sun`;
  a day not named keeps 1).
- Your own: `t.overlay(fn, warmup=..., **params)`; `warmup` is the number of returns it needs (the return lag adds
  one bar on top).

### Event overlays

An event overlay `fn(slots, bars, **params) -> dict` sees all three slots at once, after the book adds them up.
Some work on the two event targets (the close target close_to_close + overnight and the next open target
close_to_close + day) and give slots back with `t.to_slots(close, open_)`: close_to_close is the part held through
both events (the same sign at both, the smaller size), overnight and day the rest. Use it in your own event overlay
when it works on the event targets. One that names a `returns` parameter also gets the model return of the whole book on
each date: what the shares of its close target earn over the night and those of its next open target over the day. The overlays run in
the order listed.

- `t.vol_target(target, lookback, max_scale=1, bars_per_year=252)`: holds the whole book at one volatility, whatever slots its parts have. The
  scale is the one of the node overlay, from the model return of the whole book, and one scale multiplies every slot. A
  part's own volatility target still works below it. Put caps after it.
- `t.hedge(symbol, lookback, threshold=0, side="both", vol_lookbacks=[20, 500], vol_weights=[1/3, 2/3])`: trades
  `symbol` so each event target keeps its beta exposure B = sum of weight times beta inside a band. Beta is the
  rolling covariance of each symbol's close-to-close returns with the hedge symbol's over `lookback` dates, divided
  by the hedge symbol's variance; the hedge symbol's own beta is 1, so a weight the book already has there counts
  too; every beta is 0 until known, and a missing bar counts as an unchanged price. With `threshold` 0 the band is 0:
  every event ends at beta zero, and with `side` `both` each slot is hedged on its own, so the other symbols keep
  their slots. Otherwise the band is threshold / vol, where vol is the sum of `vol_weights` times
  the hedge symbol's return standard deviation over each of `vol_lookbacks`: |B| times vol, the holding's
  market-driven daily volatility, stays at most `threshold` (no hedge until vol is known; the warm-up then covers the
  longest vol window). `side`: `both` brings B back from either side, `long` hedges only a long exposure (sells the
  hedge symbol), `short` only a short one (buys it). The hedge symbol's prices must be in the run's data;
  before its first bar there is no hedge.
- `t.interval_cap(overnight, day, margin=None, separate=False)`: the overnight holding (close_to_close + overnight)
  needs at most `overnight` and the day holding (close_to_close + day) at most `day`, where the need is the sum of
  absolute weights times each symbol's `margin` rate (default 1: gross, so `interval_cap(1.35, 1.35,
  separate=True)` caps each event's gross). One common scale multiplies every slot, so the cap never raises exposure
  anywhere; with `separate=True` each holding is scaled by its own min(1, cap / need) instead (a margin cap at the
  close and another at the open). An interval with no holding does not constrain it. Put it after a hedge. A book that
  reads an `at: open` series needs `separate=True`: with the common scale the next open's value would change the
  close target decided before it, which the open-time test refuses (section 5). The need counts targets, not
  holdings: a symbol held through a date without a bar counts as 0 that date, so for that date the account can hold
  more than the cap. The account's own caps and buying power count holdings.
- `t.symbol_caps(long=None, short=None, classes=None)`: each event target holds at most `long` long and `short`
  short per symbol (None: no cap). `classes` gives other caps to named groups,
  `{"funds": {"symbols": ["SPY", "QQQ"], "long": 0.6, "short": 1.0}}`; a class that leaves out `long` or `short`
  keeps the default there, a symbol is in at most one class, and symbols the run's data lacks are ignored. A class
  with `long` and `short` 0 keeps symbols out of the book.
- `t.min_change(absolute=None, relative=None)`: per slot, the slot keeps its last taken row of weights until some
  symbol's weight moves from it by at least `absolute` and by at least `relative` of its size (each test only when
  given); then the whole new row is taken. It runs from the first date, so it is `full_history`. Each slot keeps
  its own last row, so an event target (a sum of slots) can mix rows decided on different dates: put caps
  (`interval_cap`, `symbol_caps`) and hedges after `min_change`, so they see the targets that trade.
- `t.drawdown_ladder(triggers, sizes, buffer=0, start=None)`: cuts the whole book in steps as its model equity
  falls. The model
  return on a date is what the shares of the book earn over the night and the day,
  times the size in force; at a drawdown from the running peak of at least `triggers[i]` the size drops to
  `sizes[i]` (the deepest trigger reached), and it steps back up only once the drawdown is `buffer` below a trigger.
  `triggers` rise strictly between 0 and 1, `sizes` fall strictly in (0, 1], 0 <= buffer < triggers[0]. Equity
  and peak start at the first date, or with `start` (a date, `"2026-12-15"`) at the first date on or after it,
  with size 1 before it; give a live book a `start` so its ladder does not depend on how much history it loads, and
  a backtest the same date to agree with it. It is `full_history`.

### Special blocks

Each of these answers one narrow question; most books need none of them.

On a node, among its `overlays`:

- `t.vol_ratio(short, long, short_weight=0.5, min_scale=0.5, max_scale=1.5)`: scale = vol_long / (short_weight *
  vol_short + (1 - short_weight) * vol_long) of `returns`, between `min_scale` and `max_scale`: the node shrinks
  when recent volatility is above its norm and grows when below. Each volatility is a rolling sample standard
  deviation that needs a third of its window (at least 2, at most 250 dates) and carries its last value over gaps;
  until both exist the scale is 1. Unlike `vol_target` it has no target level.
- `t.dispersion_scale(symbols, period=21, threshold=1.5, strength=1.0, window=1250)`: cuts the node when the
  assets `symbols` (at least two, all in the run's data) move apart more than usual. Dispersion is the
  cross-sectional standard deviation of their close-to-close returns, averaged over `period` dates (at least half);
  z is its z-score over `window` dates (at least a fifth). Where z > `threshold` the scale is threshold / (strength
  * z), else 1.
- `t.atr_gate(symbol, short=5, long=60, rules=[[1.2, 0.5]])`: cuts the node when `symbol`'s recent range is wide
  against its usual range. ratio = ATR(short) / ATR(long) (the true range averaged over each window, at least half of
  it); each rule `[level, factor]` gives `factor` where ratio > level, else 1, and the scale is the mean over the
  rules (1 before the ratio exists).

`dispersion_scale` and `atr_gate` read prices and declare warm-ups that cover their windows, so the short-history check
applies to them as written.

On the book, among its `event_overlays`:

- `t.pair_netting(pairs)`: for each pair `[a, b]` of opposite funds (a leveraged fund and its inverse), each event
  target holds only the net, one for one: a = max(w_a - w_b, 0), b = max(w_b - w_a, 0). Pairs apply in order; a pair
  with a symbol the run's data lacks is skipped.
- `t.event_window(input, days_before=2, days_after=2, scale=1.0, symbols=None)`: cuts weights near a dated event
  per symbol, such as an earnings report. The declared input `input` holds, per date and symbol, the date of the
  symbol's nearest event as known that day (days since 1970-01-01; missing: none known). Where the date is at most
  `days_before` business days (Monday to Friday) before the event or `days_after` after it, the weight is
  multiplied by `scale`, or by the symbol's own factor in `symbols` (`{"AAPL": 0.25}`).
- `t.stress_scale(symbol, span=63, window=63, center=0.5, low=0.75, high=1.1)`: scales the whole book by how
  stressed `symbol` is (a volatility fund, say). The state is the percentile rank (0 to 1) over `window` dates of
  log(close / EMA(close, span)); the scale falls linearly from 1 at `center` to `low` at state 1 and rises to `high`
  at state 0 (1 before the state exists). The EMA runs from the first date, so it is `full_history`.

Every block, `vol_target`, `drawdown_brake` and `priority` included, refuses invalid input by name when it is made
(`t.gross_cap(-1)`: "gross_cap: limit must be >= 0.0"; `t.vol_target(0.1, lookback=1)`: "lookback must be a whole
number >= 2"), a script's `-check` reports the same text at the Node, and a run refuses a parameter value a sweep
passes that the block would refuse. `examples/weight_books/library_book.py` uses several of
them on the sample book.

## 3. What the book outputs

The book has these outputs, per date and symbol:

- `book_close` = close_to_close + overnight: the target at the close;
- `book_open` = close_to_close + day: the target at the next open, but missing where it equals a non-zero
  `book_close`. Missing means *no decision*: the position is held through the open unchanged (repeating a weight would
  re-size it at the open's prices). A zero stays an explicit zero, so a closing exit that did not fill is retried at
  the open;
- `<node>_open` and `<node>_close` for each node standing alone (its own weights after its own overlays, before its
  parent's weight, the priority budget and the event overlays), for trackers;
- a symbol with no bar on a date is missing in every output (no decision there).

A backtest keeps only the outputs the run reads: the book's own and each tracker's node. Every other node's weights
are dropped once its parent has combined them, which saves memory on a book with many nodes (each output is rows x
symbols x 8 bytes). When the look-ahead check is turned on (`check_columns=True`),
the fold keeps every node's weights (only their non-zero cells, where that is smaller) and the check compares every
output, making each one only while it is compared: the check needs little more memory than the fold. The outputs the
run reads are the same either way. A live step keeps only what it reads; its daily look-ahead check compares every
output too.

Warm-ups are per output: along each path from a leaf, the leaf's warm-up plus each overlay's (and one bar for the
return lag of each node overlay, three in a `next_open` book); the largest path wins. A short node is not held back by a long one. A leaf's warm-up
counts each symbol's own bars, the rest counts dates: a symbol listed later trades once its leaf has its bars, and
until the hedge knows its beta (`lookback` bars) the hedge counts it as 0.

### Parameters

Every leaf, combiner and overlay parameter is a parameter of the column, with the book's value as its default:

| Part | Name |
|---|---|
| a leaf or combiner of node `trend` | `trend__lookback` |
| the weight of node or script part `trend` in its parent (0: it holds nothing, and the book still waits for its warm-up) | `trend__weight` |
| an overlay of node `trend` | `trend__vol_target__target` |
| an event overlay | `hedge__lookback`, `interval_cap__day` |
| a second block of one kind in one place | `hedge_2__lookback` |
| the whole book: the part of the account it trades (default 1) | `weight` |

Set them on the sleeve, `pt.weights("Core", BOOK, trend__lookback=80)`, so a sweep is a plain loop or
`photontest.research.optimizer.optimize`; or on a column in a script,
`Column("sample_book:SAMPLE_BOOK", out = "book_close", trend__lookback = 80)`, where `-optimize`, `sweep_script` and
MCP can vary them. MCP `list_columns` lists them, with each node's slot; `t.describe(book)` gives the same outline of
the nodes in Python (decision times as `{"at": [...], "flat": ...}`).

## 4. The sleeve

```python
import photontest as pt

core = pt.weights("Core", BOOK)
result = pt.run_backtest_advanced_fast([core, rules], data, initial_capital=1_000_000)
latest = pt.latest_weights(core, data)
```

`pt.weights(name, book, *, trackers=False, causal_check=None, **params)` returns the sleeve. `book` is a `t.book(...)`
(it runs in your own process, so there is no trust step), the `"module:NAME"` of one in a trusted module, or a tree
read from a script (`t.from_rts`). `params` are the book's parameters (above). The sleeve has two fields:

- `strategies`: the owner, a target strategy (`qty_type="weight"`) whose `target_events` read the book's
  `book_open` and `book_close`; with `trackers=True` also one tracker strategy per node (`<name>_<node>`, reading
  `<node>_open` and `<node>_close`). Each tracker trades its node's weights on its own analytic book: it never moves
  the account's cash, caps or fills, so the account's results are the same with trackers on or off;
- `columns`: the column specs the strategies read, named `<name>_<output>`.

A run takes the sleeve as it is, beside other strategies.

**Two ways to trade a book:** `pt.weights(...)` in Python and `Weights: <Node>` in a script
([below](#in-a-script)). Older forms still work and give the same fills, and new books do not need them: the
sleeve as a pair (`strategies, columns = pt.weights(...)` with `options={"feature_providers": columns}`; a column given
both ways is refused); a target strategy of your own whose `target_events` read the book's outputs; a script's four lines
`DynamicSizing: True`, `QtyType: Weight`, `TargetNextOpen: Core`, `TargetThisClose: Core`; and in a script a book written in
Python, read through two `Column("sample_book:SAMPLE_BOOK", out = "book_open")` and `out = "book_close"` items with the same
parameters, named in those two target fields (`Quantity`, `EntryTime` and `ExitTime` are refused beside them; a book with
the slot `next_open` or [decision times](#decision-times-books-on-minute-bars) has only `book_open`: `Quantity: CoreOpen`, `EntryTime: NextOpen`,
`ExitTime: NextOpen`). `causal_check="on"` on `pt.weights(...)` is the older look-ahead switch of one sleeve.

`pt.latest_weights(sleeve, data, options=None)` gives the weights decided on the last bar of `data`, one row per symbol,
from the same computation as a run: `this_close` (held after that bar's close) and `next_open` (held after the next
open; a `next_open` book has this column alone). The header is the bar's date. Equal and not zero means held through the open, with no order; 0 is flat; a
missing value means the symbol has no bar on that date, so there is no decision. Pass the run's `options` when the book
reads a `series`. These are the weights the book asks for, before the account's limits.

**A part of the account.** `pt.weights("Core", BOOK, weight=0.45)` trades the book on 45 % of the account: both event
targets are multiplied by 0.45, a missing target stays missing and a zero stays zero. The blocks inside the book
(`t.interval_cap`, `t.gross_cap`, a hedge) and the look-ahead check work on the book's own weights, before this factor;
everything the sleeve asks of the account is after it: its fills, `pt.latest_weights`, and live the logged book.
In a script it is a `Budget: 45` on a StatsGroup that lists the strategy, with the same fills. A tracker still shows its
node alone, before any weight; only a node with `t.rebalance` depends on it a little, because between two dates its
weights drift with its share of the account.

**More than the account holds.** By default the longs less the shorts can be at most 100 % of equity, and a book that
asks for more has its buys scaled down together. One info line in the run's notes and in `pt.summary` then names the
largest size asked and the limit. Longs and shorts added up are not limited: 150 % long with 150 % short runs as asked,
at 300 %, and an info line says so. `options={"enable_leverage": True, "max_leverage": 1.5}` lets the longs reach 150 %;
`t.interval_cap` or `t.gross_cap` keeps the book itself inside.

The owner trades, at each open and each close, the difference between its position and that event's target, as one net
order per symbol. The open target is sized from the book at the previous close, the close target from the book at this
close. Costs, financing, caps and the allocator work as for any target strategy
([target mode](TARGET_POSITION_MODE.md), "Event-timed targets"). The fills are in the result's `target` payload
(`external_fills`, with `decision_bar` and `event` on each decision); `get_rts_run(part="strategies")` gives each
strategy's metrics.

### In a script

The script writes the tree itself as `Node:` sections, from installed blocks only: leaves are trusted
`@pt.column` functions with one output, and the combiners and overlays are the library's (or your own, through
`Block("module:NAME", ...)`). The reader builds the same records as `t.book`, so the outputs, checks and live
behaviour are the ones above. The sample book (`sample_book.rts`):

```
Include: sample_book_parts.rts      // Node: Trend (CloseToClose), Node: Day (Day), Node: Night (Overnight)

Node: Core
    Parts: 0.6 * Trend, 0.3 * Day, 0.3 * Night
    EventOverlays: Hedge(symbol = "IDX", lookback = 60), IntervalCap(overnight = 1.0, day = 1.2)

Strategy: Core
    Weights: Core
```

`Weights:` names the Node the strategy trades, whatever its slot.

`Parts:` lists the parts, each `weight * part`; a part is another Node (so Nodes nest) or
`Leaf("module:function", keyword = value)`. `Slot:`, `Combine:` (`Sum`, `Priority(budget = ..., tiers = [...])`,
`InverseVol(vol_lookback = 60)`), `Overlays:` (`Rebalance(when = "month_end")`, `VolTarget`, `DrawdownBrake`, `GrossCap`, `Scale`, `WeekdayScale`, `VolRatio`, `DispersionScale`,
`AtrGate`) and, on the root, `EventOverlays:` (`Hedge`, `IntervalCap`, `SymbolCaps`, `PairNetting`, `MinChange`,
`EventWindow`, `StressScale`, `DrawdownLadder`) take the library's keywords; a list is `[...]` and a mapping
`{"Fri": 0.9}`. `VolTarget` fits both lists. Every number may be a Parameters name, so `-optimize` and the sweeps vary it. The full reference, the
root rule and every `-check` message: [RTS_LANGUAGE.md, Nodes](../RTS_LANGUAGE.md#nodes-photontest).

### Scripts as parts

A whole RTS script can be one part of a book: `Script("file.rts", ...)` in a Node of its own, or
`t.script("Swing", "file.rts", weight=0.4, Fast=10)` beside the nodes of `t.book(...)` in Python. The sample
`sample_scripts.rts` blends the trend leaf with a moving-average script (`script_parts/ma_cross.rts`).

- **What it adds.** The script runs as a model on its own capital, on the book's bars. After each close it adds what
  it holds after that close; for the next open, what it would hold after that open. Both are valued at the close the
  decision is made at and divided by the script's own equity, so they are weights like any part's.
- **The decision rule.** A weight for an event uses only what is known when the event is decided. The open weight
  comes from a dry run of the next open priced at this close, so a gap at the open does not change it; the gap only
  moves the script's own later fills. A close entry that the forming close gave and the final close does not is
  exited at the next open (the script is run again on final history).
- **The trade-off.** In a blend the script's stop and limit orders and intraday exits act only at the next open or
  close. The check warns about it once per script part. When those orders matter, run the script side by side as
  its own sleeve instead.
- **Drift.** The weights are fractions of the script's equity, so the book rebalances the small drift between its
  equity and the script's at each close; a `target_policy` `drift_band` suppresses those small trades.
- **Inputs.** The script's own `Column(...)` items read the book's declared inputs, dated series included (the run's
  `series` option names them once, for the book).
- **Files.** The script and its Include and list files are copied into the book when it is read; a live archive
  restarts from that copy, and an edited script makes a new version of the book. A live script part needs a
  `StartDate` inside the live history (activation refuses it otherwise), so its path does not move with the live
  history window.
- **Weights scripts nest.** A script that is a weights book itself (its Nodes, read by one plain strategy) is not
  run as a model: its Nodes join the book under the part's name (`Swing__Trend`), times the part's weight, with the
  book's look-ahead check, live hold and archive. Its own costs, caps and turn limits would be lost, so they are
  refused by name; its `StartDate` and `AccountSize` are not used. The check (an info line) and MCP's `list_columns`
  say which of the two a script part is.
- **Cost.** Each event runs the script once over its whole history on the Rust core (and again for each look-ahead
  rerun). Small and medium scripts fit the live close; check a large one with the speed tool first.

What it refuses and the field rules: [RTS_LANGUAGE.md, Scripts as parts](../RTS_LANGUAGE.md#scripts-as-parts).

## 5. Checks

The book is one column function, so it supports the look-ahead checks of every column (`COLUMNS_AND_LEARN.md`
section 6), computed once for all the outputs the run reads. In backtests the checks are **off by default** so a
normal run does not fold the book four to five times, and the run's notes and `pt.summary` say so once. Turn them on for
a run with the option `check_columns=True`, in Python and for a script alike. With the check on, a leaf that reads a
later bar, or a day weight that reads the open it trades at, stops the run; the error names the first part that reads ahead (a node before the nodes above it and the
book) and a symbol it holds. A part declared `full_history` (a drawdown from the highest equity
since the start) skips only the short-history check, only for the outputs that depend on it; the run's notes name
them. The checks sample a few dates, so a leak on other dates can pass. One test runs in a backtest by default: a book
that reads an `at: open` series is folded three more times to test that no close target uses the next open's value.
Live and paper always check automatically
(section 8, "Where look-ahead is checked").

## 6. Limits

All limits are kept in one place: [LIMITATIONS.md](../LIMITATIONS.md), "Event-timed targets", "A weights sleeve" and "A
whole script as a part of a weights book".

## 7. Speed at the live close

A close event has a fixed window. The forming bar's data ends at close - 12:20 (15:47:40), entries freeze at close -
11:50 (15:48:10) and MOC orders must be sent by close - 11:30 (15:48:30); on a half day the times follow the early
close. So once the forming data is ready, the step and the close plan have 30 s, and the last order 50 s. A plan that
is not frozen by the entry freeze sends only its exits.

`tools/bench_live_close.py` measures this window offline: it runs a weights book as a live deployment on the close
route against the stub broker (the panel provider with a fake Alpaca forming row, `core: rust`), lets the runtime
activate it, and drives the `pre_open` and close events of the last sessions through the real batch, a half day
included. Per close event it reports the forming fetch, the column, the Rust core, the whole step, the planning, the
sending and the totals, with the p50 and p95.

```bash
python tools/bench_live_close.py --symbols 50 --years 10 --events 10 [--trackers] [--json out.json]
```

Measure your own book with it before you go live (`bench(args, bars, "module:NAME", options)` takes any weights book and
its bars). The time grows with symbols times years of history: a live step runs the whole history again and builds the
result rows the live cycle reads. Sending adds time per order. The full look-ahead check runs once a day, outside the
events (section 8).

**A stopgap for a slow book: decide earlier.** A book that does not fit may set the schedule's `pre_close_minutes` up
to 30 instead of 13, for example 15: its close event starts at 15:45 (12:45 on a half day) and the forming data ends
40 s later (15:45:40), while the entry freeze and the MOC deadline stay at 15:48:10 and 15:48:30. Each minute
earlier gives the step and the plan one more minute. The cost is a less fresh forming bar: the decision is further
from the close its orders fill at, and further from the final close a backtest decides on. It fixes nothing that
grows with the book (the history rerun, the per-order costs), so use it only until those are fast enough, then go
back to 13. The tool takes the same setting (`--pre-close-minutes 15`) and reports `slack`, the time left between
the frozen plan and the entry freeze.

### Parallel leaves

A big book spends most of its fold in its leaves. The run option `fold_workers: N` (live: `portfolio_options`,
per book) forks N worker processes before the fold and gives them every leaf in walk order; the fold itself still
walks the tree in one process, takes each leaf's frame where it would have computed it, and runs the combiners,
node overlays, holds, script parts and event overlays itself. So the numbers are the serial fold's, bit for bit.
While the fold waits for a slow leaf or runs its own parts, the workers go on with later leaves, up to 9 per worker
beyond the one the fold takes next. The default 1 is the serial fold.

```python
options = {"fold_workers": 4}
```

- Backtests, Orders runs, the look-ahead check's reruns and live steps use it. The live daily look-ahead check's
  child folds serially.
- Linux only, with the fork start method (the default there up to Python 3.13); elsewhere the fold is serial, with
  one log line. Workers share the bars with the fold (copy-on-write) and send back only each leaf's frame.
- A leaf that raises in a worker is computed again in the fold's process, so it raises (or, live, holds its node)
  as in a serial fold. Leaves whose node a live rerun holds, or whose declared input is not loaded, are not sent.
- A worker that dies (killed, out of memory) or a leaf that runs 120 s in a worker stops the pool, and the fold
  finishes serially with one warning (live: `weights_fold_serial`, a digest Warning); every later fold of that
  process is serial at once, until it restarts. Workers are killed when the fold ends and when a live step passes
  its bound. A stall costs its 120 s once, before the serial fold: in live both must fit the step's bound (300 s, a
  Learn book's preparation included), or that step times out (`engine_cycle_timeout`).
- A leaf must be a plain function of the bars: what it stores in module globals stays in its worker, and a leaf
  that runs the Rust core itself hangs in a forked worker (the stall rule then finishes the fold serially). A
  whole script belongs in a script part, which always runs in the fold's process.
- Memory: each worker holds its current leaf's intermediates and the pages it writes, and the fold's process
  holds up to 9 x workers finished leaf frames ahead of its walk (rows x symbols x 8 bytes each); count workers
  times the largest leaf's peak, plus that buffer, beside the fold's own peak, and keep the sum within the host's
  free memory.

Measured on a shared 16-core laptop (load about 10) on one large book's fold alone (96 nodes, 88 leaves of uneven
size, 979 symbols x 2,756 daily rows): serial 163 s and 10.5 GB; 2 workers 109-111 s and 9.0-9.3 GB in all; 4
workers 81-89 s and 9.1-11.1 GB in all (the workers' pages counted once, PSS). Every output was identical. The
fold's own serial share (its combiners and overlays, about 30 s here) and the largest leaf bound the gain.

## 8. Live and paper

Needs PhotonLive Pro (a separate product); PhotonTest alone backtests a book and writes its next orders (an
order sheet assumes that your account holds what the test holds). The checklist
is in the [guide](../guides/WEIGHT_BOOKS.md#trade-it-live-or-on-paper). A weights sleeve trades as a normal scheduled
book whose failures are logged, alerted and traded through.

**Who can run it.** The close route only: `portfolio_options.core: rust`, a broker with auction orders (PhotonOMS
equities: market-on-open and market-on-close), a daily clock with the `pre_open` and `pre_close` triggers and
`pre_close_minutes: 13` (up to 30 as a stopgap for a slow book, section 7), `marketdata` provider `panel` with
`forming: alpaca` and a `forming_contract`, and `selector_mode: realtest`. Activation refuses every other combination
by name (`docs/live/REFERENCE.md`, "Close-timed entries"). `examples/weight_books/sample_book_paper.yaml` is a
paper config for the sample book.

**One object.** The portfolio function returns the sleeve, `return pt.weights("Core", "my_book:BOOK", ...)`, and the
deployment takes its strategies, columns and parameters from it. Name the book there: the version keeps a copy of its
module, and a `t.book(...)` built in memory is refused by name. A config may still list the columns itself in
`portfolio_options.feature_providers`, with a function that returns only `pt.weights(...)[0]`; both at once are refused.

**Setup.** Trust the book's module on the daemon (`PHOTONTEST_TRUSTED_COLUMN_MODULES`, or a `photontest.columns`
entry point). The version archive keeps a copy of the book module and of every local module it imports statically
(`import x`, `from x import y`, followed down), and pins installed packages by their distribution; a local module
that imports by name at run time (`importlib.import_module`, `__import__`) is refused, so a book that shares code
with other books keeps that code in local modules with static imports or in an installed package. A book module that
calls `t.script("Swing", "file.rts")` is refused too (the archive cannot keep the script it reads): write that book as
`Node:` sections ([below](#take-a-script-book-live)), whose tree holds the script's text. Load enough
history for the look-ahead check (twice the longest warm-up plus a margin).

**What trades.** At each `pre_open` the step decides the open targets on the previous session's final row; at each
`pre_close` it decides the close targets on the forming row (15:47, or earlier, section 7) and sends one net order per
symbol. Each event logs, per weights column, the target it traded on its decision row, each node's row, the continuing
book and whether the owner was reduce-only; the close event's block goes with its frozen close plan and the next open
logs it. On the rows the session already traded the book always gives the logged targets, so a revised bar, the final
close replacing the forming one, or a node that fails and recovers never rewrites a past target, and the model book
stays equal to the broker's.

**A limit order of a rules strategy beside the book** works from the open until the book decides at the close
(`pre_close_minutes` before it); then it is cancelled, so a price touched only in the last minutes is a fill in the
backtest and none live.

**When something fails** (all recoverable: recorded, alerted, the rest of the book trades):

- *A node fails* (a leaf, its combiner or a node overlay raises, or a declared input is not loaded): it holds its
  newest logged row in its slot; a node that never computed adds nothing. Its child nodes and its ancestors compute;
  the slots apply after the hold, so its scheduled exits happen. The daily look-ahead check runs with that node held.
  Fault `weights_node_held`, subject `<owner>/<node>`.
- *The fold fails* (an event overlay, the slot sum, the event split, a leak found by a look-ahead check): on the
  decision row the book gives the newest logged continuing book (the event overlays applied to the close_to_close
  slot alone, its hedge and caps included: the part held through both the open and the close), and the owner is
  reduce-only at that event; a failed open stays reduce-only on every rerun of that row (a past close is never planned again, so a failed close
  does not touch the next open decided from the same row). A replay keeps each logged row's flag (a fold that fails at
  a restart never blocks an open the broker traded). A part held only overnight exits at the open, a part held only in
  the day exits at the close, the continuing part stays and is never grown, and a reduce-only owner never takes shared
  room from a healthy one. Fault `weights_fold_failed` (Degraded, that owner); it does not count toward
  `failed_weight_majority`.
- *A series has no value for the event's day by its decision time* (the close decision end, or the `pre_open`
  trigger time; a value taken later is ignored): the last value is used (`stale: "missing"`: a missing one, so
  that part opens nothing new), and the event trades. Fault `series_value_stale`, subject the series name. A
  series file that does not read holds the nodes that read it, as a missing input does.
- *The open has no bar of the previous session* (the daily panel is late or its fetch fails, `market_data_incomplete`):
  the step uses the forming bars the previous close decided on. The overnight parts exit as at any open, the
  continuing part stays, no day part is opened. The forming bars are in the daemon's memory: after a restart since
  that close the owner holds, and its exits go at that day's close event.
- *The close has no forming bar* (`close_event_no_forming_bar` or `market_data_incomplete`): the owner is treated as
  after a failed fold, on the last stored bar: the day part exits at the close, the continuing part stays, no overnight
  part is opened (`weights_fold_failed` is reported beside the event's own fault). Only weights sleeves sell; a rules
  sleeve in the same book holds, as at any close without data.
- *One target owner's plan fails* (a target that is not finite): only that owner is left out (`target_plan_failed`
  names it); every other owner due at that event plans and trades.
- *A fold worker dies or a leaf stalls in one* (`fold_workers` above 1): the step finishes the fold serially, with
  the same targets, and so does every later step until the daemon restarts. Fault `weights_fold_serial` (Warning,
  digest only) at each of those events.

**Where look-ahead is checked.** Activation (an enable, a deploy, a restart that opens a new session) runs the full
check (section 5) and refuses a book that fails it. A live event does not rerun the fold five times; it runs one quick
cut test: the step's fold on the row before its decision row (the open target, and while that block is the column's
newest, the continuing book and every node's row) must equal what the open event that decided that row logged. A
leaf that reads the forming row shows there. The test is skipped when the bars through that row changed since (a
revised bar, a series value revised, a symbol added with its history: the open block logs a digest of its inputs),
after that open's fold failed (so after such an open the close and the next open skip it, and only the daily check
covers that day), and at an event whose held nodes differ from that open's. Once a day, after the
`pre_open` step is committed, the full check (cut, future-change and short-history tests) runs on that step's inputs
in a child process of the daemon: lowest priority, one book at a time, never on the event's thread, killed 10 minutes
before the close event's decision time, when the book's next event starts, and when the daemon stops. A failure
there, or of the quick test, is a leak found in live: the owner is reduce-only toward its continuing book
(`weights_fold_failed`, with the failure text); after a daily failure every event stays so until a later daily check
passes. A daily failure is kept in a small file beside the book's cycle log (`<cycle log>.weights_check`; never in
the cycle log, the checkpoint or a replay), so a restart keeps the owner reduce-only until a later daily check passes.
The daily check runs the fold as the committed step did: the step's bars plus the next bar it decided for, so an
`at: open` series gives the decision row the value the step logged. A daily check that cannot start or finish (no
thread or process for it, killed at its deadline, a fold or child error, a column it could not check) is logged, the
committed step's orders go out and the last result stands (the columns it did check take their new result), with
the Warning `weights_check_missed` (digest only) until a daily check finishes. The child is a fork of the
daemon: its reruns of the fold add to the host's memory while it runs, so on a small host give the open and close
events of big books room for it.

**Three limits.**

- The first event of a session (after an enable, a deploy, a restart that lost the cycle log, or a reseed) has no
  logged rows: a failed node adds nothing, and a failed fold gives a missing row there, so the owner holds, with the
  alert. The rows decided before that event are recomputed, not logged.
- A held node's row stands for its whole history in its ancestors' overlays (a volatility target above it sees a
  constant row), from each symbol's first bar on.
- A second close event of one session on the same bar reuses the first close's logged targets for every symbol (and
  its reduce-only flag): it makes no new weights decision, so a new exit signal seen only then waits for the next
  open.

### The daily panel file

`marketdata.path` names one parquet file with every symbol of the book:

- **Index:** `(date, symbol)`. The date is the session's date at midnight, without a time zone.
- **Columns:** `open`, `high`, `low`, `close`, `volume`, and any other column your functions read.
- **Rows:** finished sessions only, from the deployment's `data_start` on. Write the file again after each close, before the
  next morning's `pre_open`. Today's unfinished bar comes from the broker's data feed.
- **Prices:** adjusted for splits, so the newest rows are the prices as traded. After a new split the book leaves that
  symbol as it is and reports it until you load its history again.

```python
# data: a (date, symbol) index and the columns O, H, L, C, V, as for a backtest
panel = data.rename(columns={"O": "open", "H": "high", "L": "low", "C": "close", "V": "volume"})
panel.to_parquet("panel.parquet")
```

`forming_contract` also names a point-in-time file. It is for columns beside the prices that today's bar needs, listed in
`pit_columns`: the same index, with the rows dated for the *next* session. With `pit_columns: []` it is never read, but
the config must still name a path.

### Take a script book live

`t.from_rts(path, "Core")` reads the script's Node `Core` and returns its
tree as plain data (a non-root Node gives its subtree standing alone); `pt.weights("Core", spec)` takes it in place
of `"module:NAME"`. Read the script once, when you deploy, and write the spec into the book module as a constant, so
the daemon never reads the `.rts` file (the version archive keeps the module, not the script):

```python
# once: pprint.pprint(t.from_rts("sample_book.rts", "Core"), width=110, sort_dicts=False)
CORE = {"weight": 0.6, "nodes": [...], "event_overlays": [...]}   # what that printed: Python, not JSON


def paper_book():
    return pt.weights("Core", CORE)
```

The strategy's `Budget` goes with the tree, as `"weight"`: the book trades the part of the account it trades in the script.
`pt.weights("Core", CORE, weight=...)` sets another. The script's other settings do not go with it.

If the module reads the script at run time instead, name it next to the module,
`t.from_rts(Path(__file__).with_name("sample_book.rts"), "Core")`, never by a relative path (the daemon's working
directory need not be the module's folder); the `.rts` files and their `Include` files are not archived then. The
version archive keeps a copy of every leaf and `Block` module the tree names, as it does for a `Column` target, and
trusts them by the same rule.
