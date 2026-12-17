# Memory Analysis — PhotonTest Backtest Engine

This is a historical profiling note. See the [engine architecture](reference/ENGINE_ARCHITECTURE.md)
and [engine options](reference/ENGINE_OPTIONS_QUICK_REF.md) for the current engine.

**Date:** 2026-03-25  
**Context:** Investigating memory accumulation during large-universe backtests (e.g., SP500 with 500–600 symbols over 5000+ bars).

---

## TL;DR

A 600-symbol, 5000-bar backtest allocates **~500 MB** on the fast engine path (`AdvancedStrategy` + `engine_advanced_fast`) and **~3 GB+** on the deprecated portfolio path (`PortfolioStrategy` + `engine_portfolio`). The deprecated path stores everything twice (pandas DataFrame + numpy arrays) per symbol with no sharing. The fast path is efficient but has room for improvement in lazy indicator computation and multi-strategy array sharing.

---

## Reference Dimensions

All estimates use these reference parameters:

| Parameter | Value |
|-----------|-------|
| D (bars/dates) | 5,000 |
| N (symbols) | 600 |
| dtype | float32 (4 bytes) unless noted |
| Matrix size (D×N×4B) | ~11.4 MB |

---

## Memory Breakdown by Component

### Layer 1: SharedDataCache (OHLCV matrices)

**File:** `shared_data_cache.py`

- 5 matrices (O, H, L, C, V) × D×N × 4B = **~57 MB**
- Plus lightweight dicts (`date_to_row`, `symbol_to_col`, `all_dates`) — negligible

**Verdict:** ✅ Required, efficient. No action needed.

---

### Layer 2: SharedIndicatorCache

**File:** `shared_indicators.py`

Default `_default_requests()` creates indicators even when the strategy doesn't use them:

| Indicator Group | Periods/Variants | Matrices |
|----------------|-----------------|----------|
| MA | 4 periods (5, 10, 20, 50) | 4 |
| EMA | 3 periods (5, 10, 20) | 3 |
| RSI | 1 period (14) | 1 |
| ATR | 4 periods (5, 10, 14, 20) | 4 |
| ROC | 5 periods (1, 5, 10, 20, 63) | 5 |
| Lowest | 3 periods | 3 |
| Highest | 3 periods | 3 |
| ma_volume | 1 period (20) | 1 |
| ma_dollar | 2 periods | 2 |
| vol_rank | 2 periods | 2 |
| Bollinger Bands (20,2) | mid/top/bot | 3 |
| volume_ratio | 1 | 1 |
| **Subtotal (defaults)** | | **~32** |

Then strategy expressions add more (CCI, ADX, down_days, percentrank, etc.). Realistic total: **40–60 matrices per strategy**.

**Memory:** 40 × 11.4 MB ≈ **450 MB**

Note: Case-variant aliases (`ma_5`, `MA_5`, `Ma_5`) are dict references to the same ndarray — **zero extra memory**.

**Verdict:** ⚠️ Works, but wasteful. Many defaults are never used by a given strategy. See [Improvement #2](#improvement-2-lazy-indicator-computation).

---

### Layer 3: CompiledStrategyFast.matrices (per strategy)

**File:** `fast_compile.py`

Each `CompiledStrategyFast` contains:
- `entry_signals` (bool D×N) — ~3 MB
- `setup_scores` (float32 D×N) — ~11.4 MB
- `entry_limit`, `entry_stop` (optional, float32 D×N each)
- References to C/O/H/L/V and indicator matrices from the cache — **zero-copy views**

**Memory:** ~50 MB per strategy (mostly the signals + scores matrices; the rest are references).

**Verdict:** ✅ Efficient. Indicator arrays are shared, not copied.

---

### Layer 4: per_symbol_arrays (engine hot loop)

**File:** `engine_advanced_fast.py`, function `_arrays_for_symbol()`

Built at runtime for exit-rule evaluation:

```python
# Single strategy
per_symbol_arrays = [_arrays_for_symbol(j) for j in range(N)]

# Multi-strategy (line ~3633)
per_symbol_arrays = [
    [_arrays_for_symbol(j) for j in range(N)] for _ in range(S)
]
```

Each `_arrays_for_symbol(j)` creates a dict with:
- `O[:, j]`, `H[:, j]`, etc. — **column views** of the cache matrices (zero-copy)
- `min_oc_1`, `max_oc_1` — **NEW float32 arrays** (np.minimum/np.maximum allocate)
- Extra indicator matrices — views

Per symbol new allocations: 2 arrays × D × 4B = ~40 KB + Python dict overhead (~500B).

| Scenario | Memory |
|----------|--------|
| S=1, N=600 | ~30 MB |
| S=5, N=600 | ~150 MB |

**Verdict:** ⚠️ The dicts are duplicated identically across strategies in multi-strategy mode. See [Improvement #3](#improvement-3-share-per_symbol_arrays-across-strategies).

---

### Layer 5: Growing Lists (equity_curve, trades, etc.)

Per bar per strategy: `equity_curve.append(float)`, `position_history.append(int)`, exposure lists.

- 5000 bars × 8B × ~6 lists = ~240 KB per strategy
- Trade list: depends on turnover; even 10k trades × ~500B = ~5 MB

**Verdict:** ✅ Negligible.

---

### Layer 6: DEPRECATED PortfolioStrategy Path 🔴

**Files:** `portfolio_strategy.py` → `compile_for_portfolio_engine()`, `engine_portfolio.py`

This is the **primary memory offender** for code that still uses `PortfolioStrategy`:

```python
for symbol in symbols:  # 600 iterations
    symbol_df = df.xs(symbol, level='symbol')           # pandas copy
    symbol_data = self._prepare_data(symbol_df.copy())  # adds ~50+ indicator columns
    arrays = self._prepare_data_arrays(symbol_data)     # converts ALL to numpy
    # Both symbol_data (DataFrame) and arrays (dict of ndarrays) are retained!
```

**Per-symbol `_prepare_data` creates (via `_add_indicators`):**

| Indicator | Columns (with case variants) |
|-----------|------------------------------|
| MA (4 periods × 3 variants) | 12 |
| EMA (3 × 3) | 9 |
| RSI (4 × 3) | 12 |
| min_oc_1, max_oc_1 | 2 |
| Highest/Lowest + variants | 8–12 |
| Volume MAs | 4 |
| OHLCV original | 5 |
| **Total** | **~50+** |

All stored as **float64** pandas Series (8 bytes each).

Per symbol: 50 × 5000 × 8B = **~2 MB** (pandas)  
Then `_prepare_data_arrays()` converts to numpy: **another ~2 MB** (still float64)

**Total for 600 symbols:**

| Component | Memory |
|-----------|--------|
| Per-symbol pandas DataFrames | ~1.2 GB |
| Per-symbol numpy arrays dicts | ~1.2 GB |
| Setup scores (bar-by-bar eval, 3M calls) | retained in arrays |
| `date_to_idx` dicts (600 × 5000 entries) | ~150 MB |
| Vectorized matrices (entry_signals, scores, close) | ~72 MB (float64!) |
| **Total** | **~2.5–3 GB** |

**Problems:**
1. **Double storage** — pandas DataFrame + numpy arrays dict both retained per symbol
2. **No sharing** — each symbol independently computes all indicators (no matrix ops)
3. **float64** — twice the memory of float32
4. **Python-loop setup_score eval** — 5000 × 600 = 3M `evaluate_setup_score()` calls with `eval()`

**Verdict:** 🔴 This path is fundamentally inefficient. It should be migrated to the fast engine.

---

## Total Memory by Engine Path

| Component | Fast Engine | Deprecated Engine |
|-----------|------------|-------------------|
| SharedDataCache | 57 MB | — (not used) |
| SharedIndicatorCache | 450 MB | — (not used) |
| CompiledStrategyFast | 50 MB/strat | — |
| per_symbol_arrays | 30–150 MB | — |
| Portfolio compile (per-symbol) | — | 2,500–3,000 MB |
| Growing lists + trades | 5 MB | 5 MB |
| **Total (1 strategy)** | **~560 MB** | **~3,000 MB** |
| **Total (5 strategies)** | **~810 MB** | **~15 GB** (5× compile) |

---

## How to Reproduce / Measure

### Quick memory profiling script

Save as `tests/profile_memory.py` (or run inline):

```python
"""
Profile peak memory during a portfolio backtest.
Usage: python tests/profile_memory.py [--engine fast|portfolio] [--symbols 600] [--bars 5000]
"""
import argparse
import tracemalloc
import time
import numpy as np
import pandas as pd
import sys
sys.path.insert(0, ".")

def generate_fake_data(n_symbols: int, n_bars: int) -> pd.DataFrame:
    """Generate synthetic MultiIndex OHLCV data."""
    dates = pd.bdate_range("2005-01-03", periods=n_bars)
    symbols = [f"SYM{i:04d}" for i in range(n_symbols)]
    
    rows = []
    for sym in symbols:
        np.random.seed(hash(sym) % 2**31)
        close = 100 * np.cumprod(1 + np.random.randn(n_bars) * 0.02)
        high = close * (1 + np.abs(np.random.randn(n_bars) * 0.01))
        low = close * (1 - np.abs(np.random.randn(n_bars) * 0.01))
        opn = close * (1 + np.random.randn(n_bars) * 0.005)
        vol = np.random.randint(100_000, 10_000_000, size=n_bars).astype(float)
        df = pd.DataFrame({
            "O": opn, "H": high, "L": low, "C": close, "V": vol
        }, index=dates)
        df["symbol"] = sym
        rows.append(df)
    
    result = pd.concat(rows)
    result = result.set_index("symbol", append=True)
    result.index.names = ["date", "symbol"]
    return result


def profile_fast_engine(df, n_symbols):
    from photontest import AdvancedStrategy
    from photontest.runner import run_advanced_with_engine
    
    strategy = AdvancedStrategy(
        name="test_momentum",
        side="long",
        entry_setup="C > ma_20 & rsi_14 < 70",
        exit_rule="C < ma_20 | bars_held >= 10",
        setup_score="roc_5",
        max_positions=20,
        qty_type="percent",
        quantity=0.04,
    )
    
    tracemalloc.start()
    t0 = time.time()
    
    result = run_advanced_with_engine(
        strategy, df,
        initial_capital=1_000_000,
        engine="fast-single",
    )
    
    current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    elapsed = time.time() - t0
    
    print(f"\n=== FAST ENGINE ({n_symbols} symbols) ===")
    print(f"Peak memory:   {peak / 1e6:.1f} MB")
    print(f"Current memory: {current / 1e6:.1f} MB")
    print(f"Wall time:     {elapsed:.1f}s")
    print(f"Trades:        {len(result.get('trades', []))}")
    return peak


def profile_portfolio_engine(df, n_symbols):
    from photontest.portfolio_strategy import PortfolioStrategy
    from photontest.engine_portfolio import run_backtest_portfolio
    
    strategy = PortfolioStrategy(
        name="test_momentum",
        side="long",
        entry_setup="C > ma_20 & rsi_14 < 70",
        exit_rule="C < ma_20 | bars_held >= 10",
        setup_score="roc_5",
        max_positions=20,
        qty_type="percent",
        quantity=0.04,
    )
    
    tracemalloc.start()
    t0 = time.time()
    
    result = run_backtest_portfolio(strategy, df, initial_capital=1_000_000)
    
    current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    elapsed = time.time() - t0
    
    print(f"\n=== PORTFOLIO (DEPRECATED) ENGINE ({n_symbols} symbols) ===")
    print(f"Peak memory:   {peak / 1e6:.1f} MB")
    print(f"Current memory: {current / 1e6:.1f} MB")
    print(f"Wall time:     {elapsed:.1f}s")
    print(f"Trades:        {len(result.get('trades', []))}")
    return peak


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--engine", choices=["fast", "portfolio", "both"], default="both")
    parser.add_argument("--symbols", type=int, default=600)
    parser.add_argument("--bars", type=int, default=5000)
    args = parser.parse_args()
    
    print(f"Generating synthetic data: {args.symbols} symbols × {args.bars} bars...")
    df = generate_fake_data(args.symbols, args.bars)
    print(f"DataFrame shape: {df.shape}, memory: {df.memory_usage(deep=True).sum() / 1e6:.1f} MB")
    
    if args.engine in ("fast", "both"):
        profile_fast_engine(df, args.symbols)
    
    if args.engine in ("portfolio", "both"):
        profile_portfolio_engine(df, args.symbols)
```

### Running the profiler

```bash
cd /path/to/photontest
python tests/profile_memory.py --engine both --symbols 600 --bars 5000
```

### Detailed per-component breakdown with tracemalloc snapshots

For a more granular view, use `tracemalloc.take_snapshot()` at key points:

```python
import tracemalloc
tracemalloc.start(25)  # 25 frames deep

# ... run backtest ...

snapshot = tracemalloc.take_snapshot()
top_stats = snapshot.statistics("lineno")
for stat in top_stats[:20]:
    print(stat)
```

### Using memory_profiler (line-by-line)

```bash
pip install memory_profiler
python -m memory_profiler tests/profile_memory.py --engine fast --symbols 300
```

Or decorate specific functions with `@profile` and run with `mprof`:

```bash
mprof run tests/profile_memory.py --engine portfolio --symbols 600
mprof plot  # generates a time-series memory chart
```

---

## Recommended Improvements

### Improvement 1: Deprecate / Remove the PortfolioStrategy Engine Path

**Impact:** Eliminates ~2.5 GB of waste for 600-symbol runs.  
**Effort:** Medium — requires migrating any remaining `PortfolioStrategy` users to `AdvancedStrategy`.

The `PortfolioStrategy` + `engine_portfolio` path stores everything twice (pandas + numpy), per symbol, with no cross-symbol sharing. The fast engine already handles everything `PortfolioStrategy` does (max_positions, setup_score, ranking) via `AdvancedStrategy` with matrix operations.

**Migration path:**
1. Audit callers of `PortfolioStrategy` and `run_backtest_portfolio`
2. Convert to equivalent `AdvancedStrategy` definitions (fields are the same)
3. Use `run_advanced_with_engine(strategy, df, engine="fast-single")` instead
4. Verify numerical equivalence on a reference backtest
5. Mark `engine_portfolio.py` and the `compile_for_portfolio_engine` method as hard-deprecated (raise on use)

### Improvement 2: Lazy Indicator Computation

**Impact:** ~30–50% reduction in SharedIndicatorCache memory (skip unused indicators).  
**Effort:** Low — infrastructure already exists.

`shared_indicators.py` has `_default_requests()` that computes ~32 indicator matrices unconditionally. But `expr_analysis.py` already has `collect_indicator_requests()` that can parse strategy expressions and return only what's needed.

**Implementation:**
1. In `SharedIndicatorCache.__init__`, accept an optional `requests` parameter
2. If provided, compute only those indicators (skip defaults)
3. In `compile_strategy_fast()`, call `collect_indicator_requests(strategy)` and pass to cache
4. Keep `_default_requests()` as fallback when no strategy expressions are available

### Improvement 3: Share per_symbol_arrays Across Strategies

**Impact:** ~100 MB savings for 5-strategy, 600-symbol runs.  
**Effort:** Low.

In multi-strategy mode, `_arrays_for_symbol(j)` is called S×N times but produces identical dicts (all reference the same cache). Build once, reuse:

```python
# Current (wasteful):
per_symbol_arrays = [[_arrays_for_symbol(j) for j in range(N)] for _ in range(S)]

# Fixed:
shared_per_symbol = [_arrays_for_symbol(j) for j in range(N)]
per_symbol_arrays = [shared_per_symbol] * S  # same reference
```

**Caveat:** Only safe if strategies don't mutate the arrays (they don't — they only read).

### Improvement 4: Precompute min_oc_1 / max_oc_1 as Matrices

**Impact:** Eliminates the only non-view arrays in per_symbol_arrays (~24 MB for N=600).  
**Effort:** Low.

Currently `_arrays_for_symbol()` computes `min_oc_1` and `max_oc_1` per symbol. Instead, precompute once as D×N matrices in `SharedDataCache` or `SharedIndicatorCache`:

```python
# In SharedDataCache or SharedIndicatorCache:
self.min_oc_1 = np.minimum(self.O, np.roll(self.C, 1, axis=0))
self.max_oc_1 = np.maximum(self.O, np.roll(self.C, 1, axis=0))
self.min_oc_1[0, :] = np.nan  # first row has no previous close
self.max_oc_1[0, :] = np.nan
```

Then `_arrays_for_symbol(j)` just takes a view: `min_oc_1[:, j]`.

### Improvement 5: float32 Consistency

**Impact:** If any code path still uses float64, switching to float32 halves that component's memory.  
**Effort:** Low — audit and convert.

The fast engine already uses float32 for matrices. Ensure:
- `SharedIndicatorCache` outputs float32 (✅ already does)
- `CompiledStrategyFast.matrices` are float32 (✅ already does)
- Any fallback paths or ad-hoc computations don't accidentally upcast to float64

### Improvement 6: Stream Trades to Disk (Optional)

**Impact:** Only matters for very high-turnover strategies (100k+ trades).  
**Effort:** Medium.

Replace `trades.append(trade_dict)` with periodic flushes to a Parquet file. Use a buffer of ~10k trades, flush when full. Read back at the end for stats computation.

---

## Priority Order

| # | Improvement | Impact | Effort | Priority |
|---|-----------|--------|--------|----------|
| 1 | Kill deprecated PortfolioStrategy path | 🔴 ~2.5 GB | Medium | **P0** |
| 2 | Lazy indicator computation | 🟡 ~200 MB | Low | **P1** |
| 3 | Share per_symbol_arrays across strategies | 🟡 ~100 MB | Low | **P1** |
| 4 | Precompute min_oc_1/max_oc_1 as matrices | 🟢 ~24 MB | Low | **P2** |
| 5 | float32 audit | 🟢 variable | Low | **P2** |
| 6 | Stream trades to disk | 🟢 rare cases | Medium | **P3** |

---

## Files Involved

| File | Role | Memory Impact |
|------|------|---------------|
| `photontest/shared_data_cache.py` | OHLCV matrix storage | ~57 MB (efficient) |
| `photontest/shared_indicators.py` | Indicator matrix computation | ~450 MB (defaults too broad) |
| `photontest/fast_compile.py` | Strategy → matrix compilation | ~50 MB/strat (efficient) |
| `photontest/engine_advanced_fast.py` | Fast backtest loop | per_symbol_arrays duplication |
| `photontest/portfolio_strategy.py` | DEPRECATED per-symbol compile | 🔴 ~2.5 GB double-copy |
| `photontest/engine_portfolio.py` | DEPRECATED portfolio loop | 🔴 uses above |
| `photontest/strategy.py` | `_prepare_data` / `_add_indicators` | Source of per-symbol bloat |
| `photontest/expr_analysis.py` | `collect_indicator_requests()` | Key to lazy computation |
