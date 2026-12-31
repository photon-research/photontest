# Daily, weekly, and monthly strategy clocks

Date: 2026-08-07
Status: shipped Photon-native research/backtest contract

This document describes the original daily-grid interface. For the new intraday
source/test/strategy clock path, named sessions and its current verification status,
see [Mixed-timeframe backtests](MIXED_TIMEFRAME_BACKTESTS.md). The original-path
restrictions below remain scoped to that interface, not all V3 mixed-clock runs.

`AdvancedStrategy.bar_size` accepts normalized daily, weekly, or monthly values; not set (the default)
runs on the data's timeframe. `daily` is a Daily clock, stored as `decision_timeframe: 1d` (on daily data
the same run as not set). All strategies still share one supplied daily event grid; there is no second
simulation loop or calendar engine.

```python
weekly = AdvancedStrategy(
    name="weekly_trend",
    side="long",
    bar_size="weekly",
    entry_setup="C > MA(C, 20)",
    exit_rule="BarsHeld >= 4 or C < MA(C, 10)",
    entry_time="this_close",
    exit_time="next_open",
)
```

## Timing and data contract

- Unqualified OHLCV, indicators, library formulas, offsets, and static-symbol `Extern` expressions
  use the enclosing strategy's clock. Weekly/monthly values are computed on aggregated completed
  periods, not by sampling a daily indicator. This covers every formula field, including
  `entry_skip` and a formula `strategy_score`. An expression that cannot be evaluated on the
  strategy clock (an unknown name or function) fails before execution instead of becoming `NaN`.
- A completed value first becomes visible on its proven decision row. A close order may fill on
  that row; a `next_open` order first becomes eligible on the next supplied daily row.
- A leading partial period may warm indicators but cannot decide unless its boundary is proven.
  A trailing period is never assumed complete merely because the dataset ends.
- A symbol with non-finite required period-end OHLCV receives non-finite higher-period data and
  cannot create a new order from that period.
- A data column (any input column other than OHLCV) read on a strategy clock takes its value at the
  symbol's **last real bar of the period**, the bar the period close comes from. A real bar is a row
  where all of O, H, L, C and V are finite. The value is missing only when the symbol has no real bar
  in the period or the column is missing on that bar; there is no fallback to an earlier bar. This
  holds for every strategy clock (Daily, Weekly, Monthly, intraday and named Session clocks). An
  intraday bar belongs to the day of its end instant: a bar that ends at midnight closes the day
  before, and a bar that crosses midnight belongs to the day it ends in.
- `BarsHeld` counts weeks or months for weekly/monthly strategies: the one the exit fills in less the one the entry filled in. Marks, cash, fees, capacity, and
  portfolio equity continue to update on every daily row. Result `strategy_clocks` metadata records
  annualization and incomplete-period diagnostics.
- Target mode evaluates and may resize a signed position only on the strategy's decision rows.
  It reuses the shared planner, cap, fill, cash, and accounting paths. RealTest
  `DynamicSizing` imports into this mode; native timing parity is claimed only for separately
  evidenced timing cases.

## Refused forms

The accepted order slice is market orders using `this_close` or `next_open`. Non-daily
`entry_limit`, `entry_stop`, `exit_limit`, and `exit_stop` fail before execution. Intraday base data
(write `decision_timeframe='1w'` or `'1mo'` there; a script's `BarSize: Weekly` does it by itself),
quarterly/yearly clocks, mixed calendars, `CalendarSym`, special holiday/early-close
inference, and explicit nested timeframe forms are outside the contract.

Strategy-level RealTest `BarSize` imports into this Photon-native contract and emits an explicit
diagnostic. It is not labeled RealTest-compatible because native RealTest is unavailable on the
Linux implementation host. Global Settings/Import `BarSize` remains source metadata and does not
silently override the supplied portfolio data contract.

The bounded Windows request needed to evaluate stop/limit promotion is in
`docs/oracles/p9_non_daily_orders_2026-08-07/`.
The packet was executed, but its outputs did not pin daily-grid working-order lifetime. P9 therefore
closed `no_patch`, and non-daily working orders remain an intentional fail-closed boundary.
