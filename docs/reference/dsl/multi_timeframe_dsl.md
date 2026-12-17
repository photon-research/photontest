# Multi-Timeframe DSL Support — Specification

**Status:** Implemented (P1 core + P2 external data + P3 lag=0)
**Date:** 2026-03-29
**Author:** Agent + User design session

## 1. Overview

Add `Daily()`, `Hourly()`, `Weekly()`, and `TF(tf_code, expr)` functions to
the DSL expression language.  These evaluate sub-expressions on higher-timeframe
data and inject the results into the base-timeframe bar grid, enabling strategies
that combine daily indicators with intraday execution.

**Non-goal:** Lower-timeframe access (e.g., `TF(M1, ...)` on 5m data) is out
of scope and will produce a clear error.

## 2. Syntax

### 2.1 Function signatures

```
Daily(expr)                 # lag=1 (previous completed daily bar)
Daily(expr, lag)            # explicit lag: 0=current/live, 1=yesterday, N=N days ago
Hourly(expr)                # lag=1 (previous completed hourly bar)
Hourly(expr, lag)
Weekly(expr)                # lag=1 (previous completed weekly bar)
Weekly(expr, lag)
TF(tf_code, expr)           # lag=1, general form
TF(tf_code, expr, lag)      # explicit lag, general form
```

**Named aliases** (case-insensitive, consistent with rest of DSL):

| Alias       | Resolves to       |
|-------------|-------------------|
| `Daily(…)`  | `TF(D1, …)`       |
| `Hourly(…)` | `TF(H1, …)`       |
| `Weekly(…)` | `TF(W1, …)`       |

**Timeframe codes for `TF()`** (passed as NAME, not a string literal):

| Code | Timeframe | Code | Timeframe |
|------|-----------|------|-----------|
| `M1` | 1 min    | `H1` | 1 hour    |
| `M2` | 2 min    | `H4` | 4 hours   |
| `M5` | 5 min    | `D1` | 1 day     |
| `M15`| 15 min   | `W1` | 1 week    |
| `M30`| 30 min   |      |           |

Codes are case-insensitive (`M15`, `m15`, `M15` all work).

### 2.2 Grammar impact

**None.**  All forms parse as standard `FuncCall` nodes under the existing
grammar (`func_call: NAME "(" [expr ("," expr)*] ")"`).

- `Daily(ATR(5))` → `FuncCall("daily", (FuncCall("atr", (5,)),))`
- `Daily(ATR(5), 0)` → `FuncCall("daily", (FuncCall("atr", (5,)), Number(0)))`
- `TF(M15, RSI(14))` → `FuncCall("tf", (Variable("m15"), FuncCall("rsi", (14,))))`

Recognition happens in a **pre-compilation AST pass**.

**Important:** The parser lowercases all NAMEs.  The extraction pass matches
on lowercase: `daily`, `hourly`, `weekly`, `tf`.

**Why NAME codes instead of string literals:** The grammar has no STRING
terminal (`'15m'` causes a parse error).  NAME-encoded codes (`M15`, `H4`)
require zero grammar change and are natural trading-platform conventions.

### 2.3 Inner expression language

Inside `Daily(...)` the expression is the **same** DSL: same OHLCV variables,
indicator functions, operators, `#rank` cross-aggregation.  OHLCV inside the
wrapper refer to the **higher-TF bars**, not the base bars.

```python
Daily(C)                        # yesterday's daily close
Daily(ATR(5))                   # 5-day ATR as of yesterday
Daily(C > MA(C, 200))           # boolean: was close above SMA-200 yesterday?
Daily(#rank(ROC(20)))           # cross-sectional momentum rank on daily data
TF(M15, RSI(14))                # RSI-14 on previous completed 15m bar
TF(M15, Highest(H, 4))         # highest high of last 4 completed 15m bars
Hourly(C, 0)                   # current (forming) hourly close = latest bar's C
```

### 2.4 Offset `[n]` on TF calls — NOT supported

`Daily(ATR(5))[2]` **parses** (the grammar allows offset on any func_call)
but is rejected during the **validation pass** with a clear error message.
Use the lag parameter instead: `Daily(ATR(5), 2)`.

Rationale: `[n]` on TF calls creates ambiguity (additive vs replacement lag)
and the lag parameter covers all use cases cleanly.

### 2.5 Nesting — NOT supported

`Daily(Hourly(RSI(14)))` **parses** but is rejected during validation.
Each TF call must contain only base-level expressions.  The validation pass
checks recursively: no `FuncCall` named `daily`/`hourly`/`weekly`/`tf` inside
another TF call's inner expression.

### 2.6 Same-timeframe — no-op

`TF(M5, RSI(14))` on 5m base data evaluates as plain `RSI(14)` (identity).
A debug-level log is emitted.  The TF wrapper is stripped during rewrite.

### 2.7 Lag argument validation

The lag argument (second arg for aliases, third for `TF`) must be a `Number`
literal.  Variable or expression lag (e.g. `Daily(C, some_var)`) is rejected
during validation.

### 2.8 Position-context variables — NOT allowed inside TF

`Daily(fill_price * 0.95)` is rejected.  The following names are forbidden
inside TF expressions: `fill_price`, `bars_held`, `entry_price`.
These only exist per-position in the base-TF exit context.

## 3. Semantics

### 3.1 Lag rules

| Lag value | Meaning | Use case |
|-----------|---------|----------|
| 1 (default) | Previous **completed** higher-TF bar | Safe default, no lookahead |
| 0 | Current **forming** (incomplete) bar | Live/running value |
| N (N ≥ 2) | N completed bars ago | Historical lookback |

**"Completed"** means the higher-TF bar's time period has fully elapsed.  For
daily bars on equity data, that means the 16:00 ET close has occurred.

### 3.2 Broadcast (forward-fill) to base grid

Each higher-TF value is constant across all base-TF bars within the
corresponding higher-TF period.  For `lag=1`, bars in session S see the value
from session S-1.  For `lag=0`, bars in period P see the **running** value that
updates as each base bar arrives.

### 3.3 Alignment — the critical ±1 rules

#### 3.3.1 Bar-to-period mapping

Every base bar `r` maps to a **period index** `p[r]` in the higher timeframe.
The mapping is built from timestamps:

- **Daily:** `p[r] = session_id[r]` via existing `compute_session_ids`
  (handles session-boundary-shifted dates correctly).
- **Intermediate TF (15m, 1h, 4h):**
  Within each session, bars are numbered sequentially (0, 1, 2, …).
  `period_within_session = floor(bar_index_within_session / bars_per_htf_period)`
  where `bars_per_htf_period = htf_minutes / base_tf_minutes`.
  **Periods do NOT cross session boundaries** — a new session resets
  `bar_index_within_session` to 0.
- **Weekly:** `p[r] = (iso_year, iso_week)` of `base_bar[r].timestamp`
  (both components needed — `iso_week` alone is not unique across years).

**Integer-multiple validation:** The higher TF's bar duration must be an
exact integer multiple of the base TF's bar duration.  Example: 5m→15m (3x)
OK, 5m→1h (12x) OK, 2m→15m (7.5x) **error**.  Checked during validation.

#### 3.3.2 Lag=1 (default) — previous completed period

```
higher_tf_result[D_htf, N]     # evaluated on higher-TF OHLCV
shifted = roll(higher_tf_result, shift=1, axis=0)
shifted[0, :] = NaN            # first period has no predecessor

For base bar r in period p[r]:
    output[r, :] = shifted[p[r], :]
```

**Concrete example (1m base, 15m higher TF, lag=1):**

| Base bar timestamp | Period p | Lag-1 value source |
|---|---|---|
| 09:30 – 09:44 | 0 (first 15m of session) | Previous session's last 15m bar |
| 09:45 – 09:59 | 1 | Period 0 (09:30-09:44) |
| 10:00 – 10:14 | 2 | Period 1 (09:45-09:59) |
| First session ever | 0 | NaN (no predecessor) |

**Concrete example (5m base, daily higher TF, lag=1):**

| Base bar timestamp | Session date | Lag-1 value source |
|---|---|---|
| 2024-06-04 09:30 – 15:55 | 2024-06-04 | Daily bar from 2024-06-03 |
| 2024-06-05 09:30 – 15:55 | 2024-06-05 | Daily bar from 2024-06-04 |
| 2024-06-03 (first day) | 2024-06-03 | NaN (no predecessor) |

#### 3.3.3 Lag=0 — current forming period

```
For base bar r in period p[r], at position k within that period:
    running_O = O[first_bar_of_period_p]
    running_H = max(H[first_bar_of_period_p : r+1])
    running_L = min(L[first_bar_of_period_p : r+1])
    running_C = C[r]
    running_V = sum(V[first_bar_of_period_p : r+1])

Evaluate the sub-expression on the full higher-TF series where the
current period's bar is replaced with this running aggregate.
```

This is analogous to `SessionHigh`/`SessionLow` but for arbitrary time buckets.

**Performance note:** For `lag=0`, the sub-expression re-evaluates at each
base bar within the current period (the running bar's OHLCV changes).
For a K-bar period, this is K evaluations of the indicator on ~D_htf rows
instead of 1.  Acceptable for typical higher TFs (1h on 1m = 60 evals of a
small series; 1d on 5m = 78 evals).

#### 3.3.4 Lag=N (N ≥ 2)

Same as lag=1 but shifted by N periods.  `shifted[0:N, :] = NaN`.

#### 3.3.5 Daily with actual daily data vs aggregated

When actual daily data is provided (preferred for daily):

| Lag | Data source for current session S |
|-----|-----------------------------------|
| 1 | Actual daily bar for session S-1 |
| 2 | Actual daily bar for session S-2 |
| 0 | **Hybrid:** actual daily bars for completed sessions + running aggregate from today's intraday bars |

The hybrid `lag=0` for daily means: the daily-level cache has rows for each
completed day (from actual data), plus a synthetic "running today" row built
from the intraday bars seen so far (same running aggregation as 3.3.3).

**Symbol column alignment:** When using external higher-TF data, the higher-TF
cache may have a different symbol ordering than the base cache.  The broadcast
step must reorder columns to match the base cache's `symbol_to_col` mapping.
Symbols present in base but missing from higher-TF data get NaN.

### 3.4 Edge cases

| Case | Behavior |
|------|----------|
| First period (no predecessor) | NaN for lag ≥ 1 |
| Indicator warmup (e.g., MA(200) on < 200 daily bars) | NaN — same as base-TF indicator warmup. **Gotcha:** `Hourly(MA(C, 200))` needs 200 *hourly* bars (~29 trading days on equity), not 200 base bars. |
| Half-day sessions (e.g., Jul 3, Nov 29) | Period has fewer bars; aggregation still correct. Last intermediate-TF period of the session is shorter. |
| Symbol missing from higher-TF data | NaN for that symbol across all bars |
| Extra symbols in higher-TF data (not in base) | Ignored (columns not mapped) |
| Higher TF < base TF (e.g., `TF(M1, …)` on 5m) | Error: "TF timeframe must be ≥ base timeframe" |
| Higher TF not integer multiple of base TF | Error: "Higher TF must be integer multiple of base TF" |
| `Daily(…)` on daily base data | No-op: evaluates as plain expression, debug log |
| `Weekly(…)` on daily base data | Valid: aggregates daily → weekly |
| `Hourly(…)` on daily base data | Error: hourly < daily |
| Aggregated periods crossing session boundary | Forbidden: period grouping resets at session boundary |
| `Daily(fill_price …)` / position context in TF | Error: TF expressions cannot reference exit-context variables |
| Boolean results `Daily(C > MA(C,200))` | 1.0 / 0.0 float, same as all boolean expressions |
| `Daily(ATR(5))[2]` (offset on TF call) | Error: use `Daily(ATR(5), 2)` instead |
| `Daily(Hourly(C))` (nested TF) | Error: nesting not allowed |
| `Daily(C, x)` where `x` is a variable | Error: lag must be numeric literal |
| Daily data covers more history than intraday | Good — enables longer indicator warmup (e.g., MA(200) needs 1 year). The excess daily bars evaluate normally; only the overlapping date range is broadcast. |
| Session date in base data missing from daily data | NaN for that session (logged as warning) |

### 3.5 Deduplication

**Evaluation** is deduped by `(timeframe, canonical_expr)` — the higher-TF
sub-expression is evaluated once regardless of how many different lag values
reference it.  **Broadcast** is per `(timeframe, canonical_expr, lag)` since
each lag produces a different `(D_base, N)` matrix.

Canonical form: the serialized AST of the inner expression after
normalization (all names lowercased by the parser).

Example: if a strategy uses both `Daily(ATR(5))` (lag=1) and
`Daily(ATR(5), 2)` (lag=2), the daily ATR(5) is evaluated once on the
daily cache, then broadcast twice with shift=1 and shift=2.

## 4. Data resolution

### 4.1 Priority order

For each unique timeframe referenced:

| Priority | Source | When |
|----------|--------|------|
| 1 | User-provided DataFrame via `options["tf_data"][tf]` | Always preferred |
| 2 | Auto-load from PhotonData (same symbols, wider date range) | Daily/weekly when PhotonData is available |
| 3 | Aggregate from base-TF data | Intermediate TFs, or fallback for daily |

### 4.2 API

```python
result = run_backtest_advanced_fast(
    strategy, intra_df,
    initial_capital=100_000,
    options={
        "timeframe": "5m",
        "tf_data": {
            "1d": daily_df,          # user-provided actual daily bars
            # "1d": "flexdata",      # auto-load from PhotonData (alternative)
            # "1h": hourly_df,       # user-provided hourly (optional)
            # "15m" not listed       # → will aggregate from 5m base
        },
    },
)
```

### 4.3 Auto-load from PhotonData

When `tf_data[tf]` is `"flexdata"` or when daily is needed but not provided:

1. Import PhotonData lazily
2. Determine symbols from base data
3. Load `load_flexdata(symbols, start=..., end=..., timeframe=tf)`
   - For daily: extend `start` by 1 year before base data start (for MA(200) warmup)
4. Log: `"Auto-loaded {tf} data for {N} symbols from PhotonData"`

### 4.4 Aggregation from base data

When no external data is available:

1. Group base bars by `(session_id, period_within_session)`
2. Aggregate: `O=first, H=max, L=min, C=last, V=sum`
3. Periods do not cross session boundaries
4. For daily aggregation from intraday: log warning:
   *"Aggregating daily bars from intraday data. Auction open/close prices may
   differ from actual daily bars. Provide actual daily data via
   `options['tf_data']['1d']` for best accuracy."*
5. No warning for intermediate TF aggregation (standard practice)

### 4.5 Data format requirements

Higher-TF DataFrames must be in PhotonTest format:
- MultiIndex `(date, symbol)` with columns `O, H, L, C, V`
- Same symbol naming as base data
- Date range should cover at least the base data's date range
  (earlier start is fine and helps indicator warmup)

## 5. Implementation architecture

### 5.1 Pipeline position

The MTF pre-compilation pass fits into the existing engine pipeline:

```
parse expressions  (existing)
    ↓
[NEW] MTF extraction pass
    - Walk ASTs of ALL strategy expression fields:
      entry_setup, exit_rule, setup_score, setup_skip,
      entry_limit, entry_stop, exit_limit, exit_stop,
      quantity_expr, slippage
    - Identify FuncCall nodes named daily/hourly/weekly/tf
    - Extract (timeframe, inner_expr_ast, lag) tuples
    - Validate: no nesting, no position-context vars, TF ≥ base TF,
      integer multiple, lag is Number literal, no offset on TF node
    - Deduplicate evaluation by (tf, canonical_expr)
    - Deduplicate broadcast by (tf, canonical_expr, lag)
    ↓
[NEW] Higher-TF data resolution
    - For each unique timeframe: resolve data (user > PhotonData > aggregate)
    - Build SharedDataCache for each higher TF
    ↓
[NEW] Higher-TF evaluation
    - For each unique (tf, expr) pair:
      - Compute required indicators via SharedIndicatorCache.from_df()
      - Evaluate the expression via eval_row() on the higher-TF cache
      - Result: array of shape (D_htf, N)
    ↓
[NEW] Lag + broadcast
    - For each unique (tf, expr, lag):
      - If lag ≥ 1: shift higher-TF result by `lag` rows, fill leading with NaN
      - If lag = 0: build running aggregation matrices (live mode)
      - Broadcast to base grid: map period indices to base bar indices
      - Result: array of shape (D_base, N)
    ↓
[NEW] Injection + rewrite
    - Inject result arrays into cache.extra_matrices as __tf_{tf}_{hash}
    - Rewrite ASTs: replace TF FuncCall nodes with Variable(__tf_{tf}_{hash})
    - Serialize rewritten ASTs back to expression strings via ast_to_string()
    - Clone strategy with rewritten expression strings (via from_base())
    ↓
compile entry/exit signals  (existing, unchanged — receives rewritten strings)
    ↓
bar loop  (existing, unchanged)
```

**Rewrite mechanism detail:** The existing `compile_strategy_fast` parses
expression strings.  Rather than changing its interface, we:
1. Rewrite the AST (replace TF FuncCall nodes with Variable nodes)
2. Serialize the rewritten AST back to a string via `ast_to_string()`
   (~30 lines, handles all node types)
3. Clone the strategy via `AdvancedStrategy.from_base(strat, entry_setup=new_str, ...)`
4. Pass the cloned strategy to the existing compiler

This keeps the compiler interface unchanged.

### 5.2 Key functions to add

```python
# photontest/tf_resolve.py (new module)

@dataclass(frozen=True)
class TFCall:
    """Descriptor for one TF/Daily/Hourly/Weekly call found in an expression."""
    timeframe: str        # normalized: "1d", "1h", "15m", etc.
    inner_expr: Expr      # the sub-expression AST (e.g., FuncCall("atr", (5,)))
    lag: int              # 0=live, 1=default, N=N periods back
    canonical_key: str    # hash key for dedup: f"{timeframe}:{ast_repr(inner_expr)}"

# Timeframe code lookup (parser lowercases all names)
_TF_CODE_MAP = {
    "m1": "1m", "m2": "2m", "m5": "5m", "m15": "15m", "m30": "30m",
    "h1": "1h", "h4": "4h", "d1": "1d", "w1": "1w",
}
_TF_ALIAS_MAP = {"daily": "1d", "hourly": "1h", "weekly": "1w"}
_POSITION_CONTEXT_VARS = {"fill_price", "bars_held", "entry_price"}

def extract_tf_calls(expr_ast: Expr) -> list[TFCall]:
    """Walk AST, find Daily/Hourly/Weekly/TF calls, return descriptors.

    Structural walk — no id()-based mapping.  Matches on lowercased
    function name in {daily, hourly, weekly, tf}.
    """

def validate_tf_calls(
    calls: list[TFCall],
    base_tf: str,
    base_tf_minutes: int,
) -> None:
    """Validate extracted TF calls.

    Checks:
    - No nesting (no TF calls inside inner_expr)
    - No offset [n] applied to the TF FuncCall node
    - Lag is a Number literal (not a variable/expression)
    - Higher TF ≥ base TF
    - Higher TF minutes is integer multiple of base TF minutes
    - No position-context variables (fill_price, bars_held) in inner_expr
    """

def resolve_tf_data(
    tf: str,
    symbols: list[str],
    base_dates: pd.DatetimeIndex,
    tf_data_config: dict,
    base_df: pd.DataFrame | None,
    session_ids: np.ndarray,
    base_tf_minutes: int,
) -> pd.DataFrame:
    """Get higher-TF data: user-provided > PhotonData > aggregate.

    For daily with no config: try PhotonData, then aggregate with warning.
    For intermediate TFs with no config: aggregate (no warning).
    """

def aggregate_to_timeframe(
    base_df: pd.DataFrame,
    target_tf_minutes: int,
    session_ids: np.ndarray,
    base_tf_minutes: int,
) -> pd.DataFrame:
    """Aggregate base bars to higher TF.

    Groups by (session_id, floor(bar_within_session / bars_per_htf_period)).
    Periods never cross session boundaries.
    Returns MultiIndex (date, symbol) DataFrame with O, H, L, C, V.
    """

def evaluate_tf_expressions(
    tf_df: pd.DataFrame,
    expressions: dict[str, Expr],    # canonical_key → inner AST
    base_symbols: list[str],         # symbol order in base cache
    dtype: str = "float32",
) -> dict[str, np.ndarray]:
    """Evaluate sub-expressions on higher-TF data.

    Steps:
    1. Build SharedDataCache from tf_df
    2. Collect indicator requests from all expressions
    3. Build SharedIndicatorCache for needed indicators
    4. Inject indicator matrices into cache.extra_matrices
    5. Build bar context (BarNum etc.) for the higher-TF grid
    6. Loop over all higher-TF bars, build RowContext, eval_row() each expr
    7. Collect results into {canonical_key: np.ndarray(D_htf, N)}

    Column alignment: results use base_symbols column order.
    Symbols missing from higher-TF data get NaN columns.
    """

def build_period_map(
    base_dates: np.ndarray,       # (D_base,) timestamps
    target_tf: str,
    target_tf_minutes: int,
    session_ids: np.ndarray,      # (D_base,) from compute_session_ids
    base_tf_minutes: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Map base bars to higher-TF period indices.

    Returns:
      period_indices: (D_base,) int — maps each base bar to htf row index
      period_starts:  (D_base,) int — for each base bar, the index of the
                      first base bar in its period (needed for lag=0 running agg)
    """

def broadcast_to_base(
    htf_values: np.ndarray,      # (D_htf, N) — evaluated result
    period_indices: np.ndarray,  # (D_base,) → htf row index
    lag: int,
) -> np.ndarray:
    """Shift by lag periods, then broadcast to (D_base, N) grid.

    lag=0: no shift (uses current period value — caller must handle
           running aggregation separately in the evaluate step).
    lag≥1: shift htf_values by `lag` rows, fill leading with NaN,
           then index by period_indices.
    """

def rewrite_expr_ast(expr: Expr, tf_var_map: dict[str, str]) -> Expr:
    """Structural walk-and-replace: swap TF FuncCall nodes with Variable nodes.

    tf_var_map maps broadcast_key → generated variable name (e.g. __tf_1d_a3f2).
    broadcast_key = f"{tf}:{ast_repr(inner_expr)}:{lag}"
    Walks the tree recursively.  When a FuncCall is recognized as a TF call,
    looks up its broadcast_key and replaces the entire node with
    Variable(tf_var_map[broadcast_key]).
    """

def ast_to_string(node: Expr) -> str:
    """Serialize an AST back to an expression string.

    Used after rewrite to produce strings for the existing compiler.
    Handles all node types: Number, Variable, BinOp, Compare, UnaryOp,
    FuncCall, CrossAgg, Offset.  ~30 lines.
    """
```

**Variable naming convention:**
- Evaluation key: `f"{tf}:{ast_repr(inner_expr)}"` (dedup evaluation)
- Broadcast key: `f"{tf}:{ast_repr(inner_expr)}:{lag}"` (dedup broadcast)
- Variable name: `f"__tf_{tf}_{short_hash}"` injected into `extra_matrices`

Example: `Daily(ATR(5))` (lag=1) and `Daily(ATR(5), 2)` (lag=2) share one
evaluation (`1d:atr(5)`) but produce two broadcast variables
(`__tf_1d_a3f2` for lag=1, `__tf_1d_b7c1` for lag=2).

### 5.3 Integration points

| Existing code | Change |
|---|---|
| `engine_advanced_fast.py` main function | Call MTF pass after cache build, before `compile_strategy_fast`. Share higher-TF caches across strategies in multi-strategy portfolios. |
| `fast_compile.py` | Minor: pass rewritten strategy expressions (TF calls replaced with Variables). The compile function itself is unchanged. |
| `expr_eval.py` | No change — evaluation is on standard RowContext |
| `expr_ast.py` | No change — no new node types |
| `expression_grammar.lark` | No change |
| `shared_cache.py` | No change — `with_extra()` already supports adding matrices |
| `bar_context.py` | No change — `compute_session_ids` reused for period mapping |
| `shared_indicators.py` | Reused: `SharedIndicatorCache.from_df()` builds indicators on higher-TF cache |

### 5.4 Period mapping — daily with actual data

When actual daily data is provided (not aggregated), the period map cannot use
raw `session_ids` as array indices.  Instead:

1. Build `htf_date_to_row: dict[int, int]` mapping YYYYMMDD → row index in
   the daily DataFrame (from the daily cache's `date_to_row`).
2. For each base bar `r`, look up `htf_date_to_row[session_ids[r]]`.
3. If a session date is missing from the daily data, that period maps to -1
   (produces NaN after broadcast).

For aggregated data, the period map is sequential and matches the aggregated
cache's row indices directly.

### 5.5 Multi-strategy portfolios

When multiple strategies reference higher-TF data (e.g., strategy A uses
`Daily(ATR(5))` and strategy B uses `Daily(MA(C, 50))`):

1. Collect TF calls from **all** strategies before resolving data.
2. Build **one** higher-TF cache per timeframe (shared across strategies).
3. Evaluate all unique `(tf, expr)` pairs on the shared cache.
4. Inject all broadcast matrices into the base `cache.extra_matrices`.
5. Rewrite each strategy's expressions independently.

## 6. Test plan

### 6.1 Unit tests (`tests/test_tf_resolve.py`)

| Test | What it verifies |
|------|-----------------|
| `test_extract_tf_calls_daily` | Finds `Daily(ATR(5))` in expression AST |
| `test_extract_tf_calls_tf_code` | `TF(M15, RSI(14))` extracts timeframe="15m" |
| `test_extract_tf_calls_with_lag` | `Daily(ATR(5), 2)` extracts lag=2 |
| `test_extract_tf_calls_nested_error` | `Daily(Hourly(C))` raises error |
| `test_extract_tf_calls_offset_error` | `Daily(C)[2]` in Offset node raises error |
| `test_extract_tf_calls_lower_tf_error` | `TF(M1, C)` on 5m base raises error |
| `test_extract_tf_calls_non_multiple_error` | `TF(M15, C)` on 2m base raises error (7.5x) |
| `test_extract_tf_calls_position_context_error` | `Daily(fill_price)` raises error |
| `test_extract_tf_calls_variable_lag_error` | `Daily(C, x)` raises error (lag not literal) |
| `test_extract_tf_calls_same_tf_noop` | `TF(M5, RSI(14))` on 5m → no-op |
| `test_extract_dedup_evaluation` | `Daily(ATR(5))` + `Daily(ATR(5), 2)` → 1 evaluation, 2 broadcasts |
| `test_aggregate_to_15m` | 1m bars → correct 15m OHLCV (O=first, H=max, L=min, C=last, V=sum) |
| `test_aggregate_session_boundary` | 15m periods don't cross session boundary |
| `test_aggregate_half_day` | Fewer bars on half-day → shorter last period, correct aggregation |
| `test_broadcast_lag1` | Lag=1 shift: period P sees period P-1 value |
| `test_broadcast_lag1_first_period_nan` | First period → NaN |
| `test_broadcast_lag2` | Lag=2: first 2 periods NaN |
| `test_period_map_daily` | Daily period map uses session_ids correctly |
| `test_period_map_daily_actual_data` | Period map with actual daily DF uses date_to_row lookup |
| `test_period_map_15m` | 15m periods within session, reset at session boundary |
| `test_rewrite_ast` | TF calls replaced with Variable nodes, non-TF nodes unchanged |
| `test_symbol_column_alignment` | Higher-TF with different symbol order → reordered to match base |

### 6.2 Integration tests (`tests/test_tf_integration.py`)

Uses synthetic deterministic data (small DataFrames, known values).

| Test | What it verifies |
|------|-----------------|
| `test_daily_sma_on_5m_data` | `Daily(MA(C,20))` produces correct values matching hand-computed daily SMA |
| `test_daily_close_lag1_is_yesterday` | `Daily(C)` on each intraday bar equals the previous session's last close |
| `test_daily_lag0_vs_lag1` | `Daily(C,0)` ≠ `Daily(C,1)` and lag0 updates intraday (P3) |
| `test_daily_with_provided_df` | User-provided daily_df used over aggregation (P2) |
| `test_daily_actual_vs_aggregated_differ` | Actual daily data produces different values than aggregated (P2) |
| `test_hourly_rsi_on_5m` | `Hourly(RSI(14))` matches RSI on hourly-aggregated data |
| `test_tf_m15_on_1m` | `TF(M15, C)` correctly aggregates and lags |
| `test_multi_tf_daily_plus_hourly` | Both `Daily(…)` and `Hourly(…)` in same expression |
| `test_cross_agg_in_tf` | `Daily(#rank(ROC(20)))` works correctly |
| `test_entry_and_exit_use_tf` | TF values available in both entry_setup and exit_rule |
| `test_multi_strategy_shares_tf_cache` | Two strategies using Daily() share one daily cache evaluation |
| `test_daily_on_daily_data_noop` | `Daily(MA(C,20))` on daily base = plain `MA(C,20)` |

### 6.3 E2E tests (`tests/test_tf_e2e.py`)

Run actual strategies on real parquet fixtures:

| Test | Strategy |
|------|----------|
| `test_daily_trend_intraday_breakout` | `Daily(C > MA(C,50)) & H > SessionOpen + Daily(ATR(5)) * 0.5` on QQQ 5m |
| `test_triple_timeframe` | `Daily(…) & Hourly(…)` on ETFs 5m |
| `test_tf_15m_breakout_on_1m` | `TF('15m', Highest(H,4))` breakout (if 1m data available) |

## 7. Phased delivery

| Phase | Scope | Effort |
|-------|-------|--------|
| **P1: Core** | ✅ Extraction, validation, aggregation, evaluation, broadcast (lag≥1), AST rewrite, engine integration. All aliases working. Unit + integration + E2E tests. | ~400 LOC |
| **P2: External data** | ✅ `resolve_tf_data` (user DataFrame > PhotonData > aggregate). Symbol column alignment. `htf_date_to_row` for actual daily data. | ~80 LOC |
| **P3: lag=0 (live)** | ✅ `evaluate_tf_lag0` with running OHLCV aggregation. Fast path (OHLCV-only) + slow path (indicator expressions). | ~150 LOC |
| **P4: Docs + examples** | ✅ COOKBOOK.md, MTF strategy examples, E2E tests on real data. | ~80 LOC |

All phases implemented. The MTF feature is fully functional.

## 8. Examples

### 8.1 Daily trend + intraday breakout (most common pattern)

```python
from photontest.data import load_flexdata
from photontest.advanced_strategy import AdvancedStrategy
from photontest.engine_advanced_fast import run_backtest_advanced_fast

# Load intraday data
intra = load_flexdata(["QQQ"], start="2024-06-01", end="2024-12-31", timeframe="5m", realtime=False)

# Optionally load actual daily data (preferred for accuracy)
daily = load_flexdata(["QQQ"], start="2023-01-01", end="2024-12-31", timeframe="1d", realtime=False)

strategy = AdvancedStrategy(
    name="DailyTrend_IntradayBreakout",
    side="long",
    entry_setup="Daily(C > MA(C, 200)) & H > SessionOpen + Daily(ATR(5)) * 0.5 & SessionBarNum > 1",
    exit_rule="EndOfDay == 1",
    exit_stop="fill_price - Daily(ATR(5)) * 1.0",
    max_positions=1,
    qty_type="percent",
    quantity=0.95,
)

result = run_backtest_advanced_fast(
    strategy, intra,
    initial_capital=100_000,
    options={
        "timeframe": "5m",
        "tf_data": {"1d": daily},   # actual daily bars with auction prices
    },
)
```

### 8.2 Triple timeframe (daily + hourly + 1m entry)

```python
strategy = AdvancedStrategy(
    name="Triple_Screen",
    side="long",
    entry_setup="Daily(C > MA(C, 50)) & Hourly(RSI(14) < 35) & C < SessionLow[1]",
    exit_rule="Hourly(RSI(14)) > 65 | EndOfDay == 1",
    max_positions=1,
    qty_type="percent",
    quantity=0.95,
)
# Hourly data aggregated from 1m base automatically
```

### 8.3 15-minute structure via TF() general form

```python
strategy = AdvancedStrategy(
    name="M15_Breakout",
    side="long",
    entry_setup="TF(M15, C > Highest(H, 4)) & Daily(C > MA(C, 200))",
    exit_rule="TF(M15, RSI(14)) > 70 | EndOfDay == 1",
    max_positions=1,
    qty_type="percent",
    quantity=0.95,
)
```

### 8.4 Live/forming bar (lag=0)

```python
strategy = AdvancedStrategy(
    name="Hourly_Live_MR",
    side="long",
    entry_setup="Daily(C > MA(C, 50)) & Hourly(RSI(14), 0) < 25",  # RSI on current forming hour
    exit_rule="Hourly(RSI(14), 0) > 55 | EndOfDay == 1",
    max_positions=1,
    qty_type="percent",
    quantity=0.95,
)
```

## 9. Additional notes

### 9.1 Indicator offsets inside TF are additive with the TF lag

`TF(M15, Highest(H, 4)[1])` with default lag=1 means: evaluate
`Highest(H, 4)[1]` on 15m bars (which itself looks back 1 bar in 15m space),
then lag the entire result by 1 more period.  Effective total lookback = 2
periods.  This is consistent and correct, but users should be aware.

For most use cases, the TF lag alone suffices — no need for `[n]` inside the
TF expression.  `TF(M15, Highest(H, 4))` with lag=1 already gives the
highest of the last 4 *completed* 15m bars (the 4 bars ending at the
previous period).

### 9.2 `vars` substitution interaction

`vars` substitution is text-level and happens before parsing.  TF calls
created by variable expansion work naturally:

```python
vars={"trend": "Daily(C > MA(C, 200))"}
entry_setup="{trend} & H > SessionOpen + Daily(ATR(5)) * 0.5"
# After substitution: "Daily(C > MA(C, 200)) & H > SessionOpen + Daily(ATR(5)) * 0.5"
# Parsed, then MTF extraction finds both Daily() calls.  Works correctly.
```

### 9.3 MCP / JSON PortfolioConfig limitation

`tf_data` with DataFrames is Python-API only.  For MCP/JSON workflows:
- `"tf_data": {"1d": "flexdata"}` — auto-load from PhotonData (works in JSON)
- `"tf_data": {"1d": "aggregate"}` — explicit aggregation fallback (works in JSON)
- User-provided DataFrames require the Python API

### 9.4 Logging levels

| Event | Level |
|-------|-------|
| Auto-loaded TF data from PhotonData | `INFO` |
| Aggregating daily from intraday (auction price caveat) | `WARNING` |
| Same-TF no-op (e.g. `TF(M5,…)` on 5m) | `DEBUG` |
| Session date missing from daily data | `WARNING` |
| TF expressions found and processed | `DEBUG` |
