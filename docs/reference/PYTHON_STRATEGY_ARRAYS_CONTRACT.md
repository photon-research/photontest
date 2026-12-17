# Python Strategy Arrays Contract

This document defines the `arrays` object passed to Python strategy callbacks:

- `evaluate_exit(bar, symbol_idx, fill_price, bars_held, arrays)`
- `evaluate_exit_stop(bar, symbol_idx, fill_price, bars_held, arrays)`
- `evaluate_exit_limit(bar, symbol_idx, fill_price, bars_held, arrays)`
- `evaluate_quantity(bar, symbol_idx, arrays)`
- `evaluate_slippage(bar, symbol_idx, fill_price, bars_held, arrays)`

The same `arrays` dict is also available as `ctx.arrays` in context-based hooks
(`on_exit(ctx)`, `on_exit_stop(ctx)`, `on_exit_limit(ctx)`, `on_quantity(ctx)`,
`on_slippage(ctx)`, `on_entry(ctx)`). All contracts below apply identically.

## Shape and scope

- `arrays` is a `dict[str, np.ndarray]`.
- Each value is a **1D per-symbol history** of shape `(D,)` (not `(D, N)`).
- `bar` is the index into those arrays.

## Guaranteed keys

- `O`, `H`, `L`, `C`, `V`: OHLCV vectors, each shape `(D,)`.
- `_dates`: date/timestamp vector aligned to bars, shape `(D,)`.

## Optional keys

- Any computed indicator in `cache.extra_matrices` that can be sliced per symbol.
- Keys keep their indicator names (for example: `ma_20`, `rsi_14`, `atr_14`).

## Read-only contract

Treat `arrays` values as read-only. They are shared views into engine/cache memory.
Mutating them can corrupt strategy evaluation and backtest state.

## Access patterns

```python
c_now = arrays["C"][bar]
c_prev = arrays["C"][bar - 1] if bar > 0 else np.nan
last_20 = arrays["C"][max(0, bar - 19):bar + 1]
dt = arrays["_dates"][bar]
```
