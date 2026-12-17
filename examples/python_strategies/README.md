# Python Strategies Guide

Python strategies give you full programmatic control over entry/exit logic while
plugging into PhotonTest's backtesting infrastructure (shared data cache,
indicators, portfolio management, metrics).

## Quick start

Use the environment from the [source install](../../README.md#quick-start).
This example generates its own prices. Python strategy callbacks run through
the Python engine, which may compile on the first run.

```python
import numpy as np
from photontest.python_strategy import PythonStrategy
from photontest.engine.python_portfolio import run_backtest_protocol
from photontest.examples.research_journey import demo_data

class MyStrategy(PythonStrategy):
    name = "my_momentum"
    side = "long"
    max_positions = 5
    qty_type = "percent"
    quantity = 0.2

    def indicator_requests(self):
        return ["ma_20", "roc_5"]

    def compile_entries(self, cache):
        C, ma = cache.C, cache.extra_matrices["ma_20"]
        roc = cache.extra_matrices["roc_5"]
        D, N = C.shape
        sig = np.zeros((D, N), dtype=bool)
        for r in range(1, D):
            sig[r] = (C[r-1] > ma[r-1]) & (roc[r-1] > 0)
        return sig

    def evaluate_exit(self, bar, symbol_idx, fill_price, bars_held, arrays):
        if bars_held >= 10:
            return True
        return arrays["C"][bar] < arrays["ma_20"][bar]

df = demo_data()
result = run_backtest_protocol(MyStrategy(), df, initial_capital=100_000)
```

## Class attributes (required)

| Attribute | Type | Description |
|-----------|------|-------------|
| `name` | `str` | Strategy identifier (unique within portfolio) |
| `side` | `str` | `"long"` or `"short"` |
| `max_positions` | `int` | Maximum concurrent positions |
| `qty_type` | `str` | `"percent"`, `"shares"`, or `"money"` |
| `quantity` | `float` | Size per position (e.g. `0.2` = 20% of equity) |

Optional: `group` (str), `max_setups` (int).

## Methods overview

### Vectorized (called once before bar loop)

| Method | Required? | Returns | Purpose |
|--------|-----------|---------|---------|
| `compile_entries(cache)` | Yes* | `np.ndarray` bool (D×N) | Entry signal matrix |
| `compile_scores(cache)` | No | `np.ndarray` float (D×N) | Ranking (higher = enters first) |
| `compile_entry_limits(cache)` | No | `np.ndarray` float (D×N) or None | Limit entry prices |
| `compile_entry_stops(cache)` | No | `np.ndarray` float (D×N) or None | Stop entry prices |
| `indicator_requests()` | No | `list[str]` | Auto-compute indicators |

*Not required if `on_entry(ctx)` is defined (see below).

### Per-bar callbacks (called inside the bar loop)

| Method | Required? | Returns | Purpose |
|--------|-----------|---------|---------|
| `evaluate_exit(bar, symbol_idx, fill_price, bars_held, arrays)` | Yes* | `bool` | Exit decision |
| `evaluate_exit_stop(...)` | No | `float` or `None` | Stop loss price |
| `evaluate_exit_limit(...)` | No | `float` or `None` | Take profit price |
| `evaluate_quantity(bar, symbol_idx, arrays)` | No | `float` or `None` | Dynamic position size |
| `evaluate_slippage(bar, symbol_idx, fill_price, bars_held, arrays)` | No | `float` or `None` | Custom slippage |

*Not required if `on_exit(ctx)` is defined.

## Context-based hooks (optional, take precedence)

Define these directly on your subclass. When defined, they replace the
corresponding `compile_*` / `evaluate_*` method.

| Hook | Replaces | Signature | Returns |
|------|----------|-----------|---------|
| `on_entry(ctx)` | `compile_entries` | `ctx: ProtocolBarContext` | `bool` |
| `on_exit(ctx)` | `evaluate_exit` | `ctx: ProtocolBarContext` | `bool` |
| `on_exit_stop(ctx)` | `evaluate_exit_stop` | `ctx: ProtocolBarContext` | `float \| None` |
| `on_exit_limit(ctx)` | `evaluate_exit_limit` | `ctx: ProtocolBarContext` | `float \| None` |
| `on_quantity(ctx)` | `evaluate_quantity` | `ctx: ProtocolBarContext` | `float \| None` |
| `on_slippage(ctx)` | `evaluate_slippage` | `ctx: ProtocolBarContext` | `float \| None` |

### `ProtocolBarContext` fields

```python
ctx.bar              # int — current bar index
ctx.date             # pd.Timestamp
ctx.symbol_idx       # int — column in cache matrices
ctx.symbol           # str — e.g. "AAPL"
ctx.side             # str — "long" / "short"
ctx.arrays           # dict[str, np.ndarray] — per-symbol 1D arrays
ctx.fill_price       # float — entry price (0.0 if no position yet)
ctx.bars_held        # int — bars since entry (0 if no position)
ctx.unrealized_pnl   # float
ctx.equity           # float — current portfolio equity
ctx.cash             # float — available cash
ctx.num_active_positions  # int — positions held by this strategy
ctx.positions        # list[PositionInfo] — all open positions (live snapshot)
```

### `ProtocolBarContext` helpers

```python
ctx.prev("C", 1)       # float | None — close 1 bar ago (None if bar 0)
ctx.prev("ma_20", 3)   # float | None — ma_20 three bars ago
ctx.window("C", 5)     # np.ndarray — last 5 closes (may be < 5 at start)
```

### `PositionInfo` (in `ctx.positions`)

```python
for pos in ctx.positions:
    pos.symbol         # str
    pos.symbol_idx     # int
    pos.fill_price     # float
    pos.bars_held      # int
    pos.unrealized_pnl # float
    pos.side           # str
```

## `arrays` dict (for `evaluate_*` callbacks)

Each value is a **1D** array of shape `(D,)` for that symbol only. Index with
`arrays["C"][bar]`, not `arrays["C"][bar, col]`.

**Guaranteed keys:** `O`, `H`, `L`, `C`, `V`, `_dates`

**Indicator keys:** any indicator from `indicator_requests()` or
`cache.extra_matrices` — e.g. `arrays["ma_20"][bar]`.

**Read-only** — these are views into shared engine memory.

## `indicator_requests()`

Declare indicators your strategy needs. They are auto-computed into
`cache.extra_matrices` before `compile_entries` runs.

```python
def indicator_requests(self):
    return ["ma_20", "rsi_14", "atr_14", "ema_50", "roc_10"]
```

Supported families: `ma`, `ema`, `rsi`, `atr`, `roc`, `adx`, `cci`, `stddev`,
`ma_volume`, `ma_dollar`, `highest_H_{n}`, `lowest_L_{n}`.

Unknown names raise `ValueError` at compile time.

## `on_entry` vs `compile_entries`

| | `compile_entries` | `on_entry(ctx)` |
|---|---|---|
| **When called** | Once, before bar loop | Every bar × every candidate symbol |
| **Returns** | D×N bool matrix | Single `bool` |
| **Performance** | Fast (vectorized) | Slower (O(D×N) Python calls) |
| **Access to** | `cache` (matrices) | `ctx` (equity, positions, prev/window) |
| **Use when** | Entry logic is purely price/indicator based | Need adaptive logic (equity filters, position-aware entries) |

When `on_entry` is defined, `compile_entries` is **never called**. Ranking by
`compile_scores` still applies.

## Running strategies

Python strategies run on the main engine, with the engine's options and fills: market
orders at the next open, stop and limit orders that the open gaps through fill at the open,
exit levels work from the entry bar, `liquidate_on_end` defaults to `False` (positions open at
the end stay open), and a symbol whose market exit fills at an open can be entered again at
that open (`entry_require_flat_prev_close=True` waits for a flat close instead).

```python
from photontest.engine.python_portfolio import run_backtest_protocol

# Single strategy
result = run_backtest_protocol(strategy, df, initial_capital=100_000)

# Portfolio (multiple strategies)
results = run_backtest_protocol([strat_a, strat_b], df, initial_capital=100_000)

# With options
result = run_backtest_protocol(strategy, df,
    initial_capital=100_000,
    options={"fee_model": "commission", "commission_rate": 10.0, "liquidate_on_end": True})
```

## Result dict

```python
result["trades"]          # list[dict] — each trade with entry/exit info
result["equity_curve"]    # list[float] — equity per bar
result["final_equity"]    # float
result["symbols"]         # list[str]
result["strategy_name"]   # str
result["initial_capital"] # float
```

Trades are the engine's records: `entry_date` / `exit_date` (bar indices into
`result["bar_dates"]`), `entry_price`, `exit_price`, `symbol`, `side`, `shares`, `gross_pnl`,
`pnl` (net of commissions), `bars_held`, `slippage`, `entry_commission`, `exit_commission`,
`entry_kind`, `exit_kind`, and `mae_pnl` / `mfe_pnl` (fractions) when `track_excursions` is on.

## Gotchas

1. **Timing:** a `compile_entries` signal on row `r` is read at the close of `r`
   and fills at the next bar's open (limit and stop prices on row `r` work on the
   next bar). `ctx.bars_held` is 1 on the entry bar; an exit level priced for the
   entry bar itself sees `bars_held == 0`.

2. **`arrays` indexing:** Arrays are 1D per-symbol `(D,)`, not 2D `(D, N)`.
   Use `arrays["C"][bar]`, not `arrays["C"][bar, col]`.

3. **`on_entry` performance:** Called for every non-active symbol on every bar.
   Keep it fast. If your logic is purely based on price/indicators, prefer
   `compile_entries` (vectorized, ~100x faster on large universes).

4. **`indicator_requests` naming:** Must follow `{family}_{period}` — e.g.
   `"ma_20"`, not `"MA(C,20)"` or `"sma_20"`.

5. **`max_positions` enforcement:** The engine enforces `max_positions` via
   slot allocation. `on_entry` provides additional filtering but does not
   replace `max_positions`.

6. **Short strategies:** Set `side = "short"`. Exit stop/limit semantics are
   automatically inverted by the engine.

7. **`compile_entries` not needed with `on_entry`:** When you define `on_entry`,
   you do not need to implement `compile_entries`. The engine skips it entirely.

8. **`evaluate_exit` not needed with `on_exit`:** Same pattern — `on_exit(ctx)`
   replaces `evaluate_exit`.

## Examples in this folder

| File | Data | Features |
|------|------|----------|
| `run_example.py` | Generated | Basic long, `compile_entries` |
| `momentum_python.py` | Supply bars for multiple symbols | `indicator_requests`, `compile_entries`, `compile_scores` |
| `mean_reversion_python.py` | Supply bars for multiple symbols | `indicator_requests`, stop loss, RSI-based exits |
| `adaptive_breakout_python.py` | Supply bars for one symbol | `on_entry(ctx)`, `on_exit(ctx)`, `on_exit_stop(ctx)`, `ctx.window()` |
| `short_meanrev_python.py` | Supply bars for multiple symbols | Short side, `on_exit(ctx)`, `on_exit_stop(ctx)`, `ctx.positions` |

## Computing metrics

```python
from photontest.metrics.reporting import calculate_stats

stats = calculate_stats(result)  # pd.Series with Sharpe, MaxDD, ROR, etc.
print(stats)
```
