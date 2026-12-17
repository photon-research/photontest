"""Strategy Context Pack - documentation and examples for LLM agents.

This module provides structured context that helps LLMs generate valid
PhotonTest strategy code and portfolio configurations.
"""
from __future__ import annotations

STRATEGY_SYNTAX_GUIDE = """
# PhotonTest Strategy Syntax Guide

## Overview
PhotonTest strategies are defined using a declarative configuration with expression-based rules.
Strategies can be single-stock or portfolio-based (multi-symbol).

## StrategyConfig Fields

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| name | str | Yes | Unique strategy identifier |
| side | str | No | "long" or "short" (default: "long") |
| entry_setup | str | Yes | Expression that must be True to enter a position |
| exit_rule | str | Yes | Expression that must be True to exit a position |
| setup_score | str | No | Expression to rank candidates when multiple signals (higher = better) |
| max_positions | int | No | Maximum concurrent positions (default: 5) |
| qty_type | str | No | "percent", "fraction", "money", "shares" (default: "percent") |
| quantity | float | No | Position size based on qty_type (default: 0.2 = 20%). IMPORTANT: for qty_type "percent"/"fraction", quantity must be in (0, 1]. |
| slippage | str | No | Slippage expression (e.g., "0.001 * fill_price") |
| indicators | list[str] | No | Optional. The modern engine infers indicators from expressions; keep empty unless you need legacy behavior. |
| entry_limit | str | No | Entry limit order price expression (modern engines only: photon, advanced_fast) |
| entry_stop | str | No | Entry stop order price expression (modern engines only: photon, advanced_fast) |
| exit_limit | str | No | Exit limit order price expression (modern engines only: photon, advanced_fast) |
| exit_stop | str | No | Exit stop order price expression (modern engines only: photon, advanced_fast) |
| quantity_expr | str | No | Dynamic sizing expression (modern engines only: photon, advanced_fast) |

## Engine Notes
- Default engine is `photon`.
- `advanced_fast` remains a valid explicit engine option for modern-engine workflows.
- **Limit/stop orders require a modern engine (`photon` or `advanced_fast`)**.
- Prefer function forms like `MA(20)`, `ATR(7)`, `HHV(H,252)`; they are rewritten to canonical indicator series and computed automatically.

## Expression Syntax

### Price/Volume Variables
- `O`, `H`, `L`, `C`, `V` - Current bar's Open, High, Low, Close, Volume
- `O[n]`, `C[n]` - Values from n bars ago (e.g., `C[1]` = yesterday's close)

### Indicators / Functions (recommended form)
Use function calls in expressions; they are rewritten to canonical series names and computed automatically:
- `MA(20)` or `MA(C,20)` → `ma_20`
- `EMA(20)` or `EMA(C,20)` → `ema_20`
- `RSI(14)` or `RSI(C,14)` → `rsi_14`
- `ATR(7)` → `atr_7`
- `ROC(20)` or `ROC(C,20)` → `roc_20`
- `Highest(H,252)` or `HHV(H,252)` → `highest_H_252`
- `Lowest(L,20)` or `LLV(L,20)` → `lowest_L_20`
- Volume / liquidity helpers:
  - `MA(V,30)` → `ma_volume_30` (30d average volume)
  - `MA(V*C,30)` → `ma_dollar_30` (30d average dollar volume)
- Bollinger:
  - `BBTOP(20,2)`, `BBMID(20,2)`, `BBBOT(20,2)` → `bbtop_20`, `bbmid_20`, `bbbot_20`

Author new strategies with the function-call form above. Treat names like `ma_20`, `rsi_14`, and
`highest_H_252` as internal rewritten matrix identities, not the preferred public authoring surface.

### Position Variables (modern-engine exit/order expressions)
- `bars_held`
- `fill_price`
- `high_since_entry`, `low_since_entry`
- `close_high_since_entry`, `close_low_since_entry`

Compatibility aliases accepted in exit context: `trailing_high` / `trail_high` / `highest_since_entry` → `high_since_entry`, and `trailing_low` / `trail_low` / `lowest_since_entry` → `low_since_entry`. Prefer the `*_since_entry` names in new strategies.

### Operators
- Comparison: `>`, `<`, `>=`, `<=`, `==`, `!=`
- Logical: `&` (and), `|` (or), `~` (not)
- Math: `+`, `-`, `*`, `/`, `%`
- Use parentheses for precedence: `(C > MA(20)) & (RSI(14) < 30)`

### Functions
- `Cross(a, b)` - True when `a` crosses above `b`
- `Min(a, b)`, `Max(a, b)`, `Abs(x)`, `Log(x)`, `Sqrt(x)` and other RealTest-style helpers

## Execution Semantics (modern engines)
- **Bar timing**:
  - `entry_setup` / `setup_score` are evaluated using data available on the current bar.
  - Market entries/exits fill on the **next bar** (default at **open**; controlled by `price_on_market`).
  - Stop/limit orders can fill **intraday** on the fill bar using that bar’s `H`/`L` (and can fill on the entry bar once placed, depending on engine flow).
- **Stop/limit trigger rules**:
  - **EntryStop (long)** fills if `H >= entry_stop`; **EntryLimit (long)** fills if `L <= entry_limit`.
  - **ExitStop (long)** fills if `L <= exit_stop`; **ExitLimit (long)** fills if `H >= exit_limit`.
  - Shorts are the symmetric inverse.
- **Gap handling**:
  - Entries are gap-aware (if the open gaps through the stop/limit level, fill at open).
  - Exits are gap-aware too: a stop or limit exit whose level the open gaps through fills at the open.
- **Exit priority**: market exit > stop exit > limit exit > `exit_rule` market exit.
- **Lookahead safety**: for breakouts, use yesterday’s level: `HHV(H,252)[1]` (not `HHV(H,252)`).

## Trailing Stops (important for agent strategy generation)
- There is now built-in per-position watermark state for exit-side expressions:
  - `high_since_entry`, `low_since_entry`
  - `close_high_since_entry`, `close_low_since_entry`
- Compatibility aliases such as `trailing_high` and `trail_high` are accepted, but prefer the `*_since_entry` names.
- For trailing stops, prefer expressions like:
  - `exit_stop="high_since_entry - 2 * ATR(14)"`
  - `exit_rule="C < close_high_since_entry - 2 * ATR(14)"`
- Do not present `HHV(..., bars_held+1)` as the canonical trail-since-entry API.

## Advanced Portfolio Patterns (generic, production-safe)
These are framework capabilities you can use for complex multi-strategy crypto portfolios (no proprietary strategy logic implied).

### Trading window vs data window (warmup)
If you use long lookbacks (e.g., 252-day breakouts) or cumulative series (e.g., all-time highs), you often want:
- **Load a longer history** than the trading window (so indicators “warm up” correctly)
- **Restrict trading** to a later window via engine options (when available), e.g. `analysis_start` / `analysis_end`

### Engine options knobs (pass via `run_backtest(engine_options=...)`)
- If using MCP: you can call `get_engine_options_schema` / `validate_engine_options` to discover keys and sanitize defaults.
- Also see `docs/reference/ENGINE_OPTIONS_QUICK_REF.md` for common keys; keep `engine_options` minimal and explicit.
- Common advanced knobs:
  - `allocator_mode`: RealTest-like allocation vs simpler modes (exact enums vary; inspect schema).
  - `shared_cash`: when True, strategies share a common cash pool (portfolio-style compounding).
  - `exposure_mode`: `"weight"` vs `"absolute"` (controls how exposure caps interpret `NetExp`).
  - `stats_groups`: group-level caps like MaxSameSym (symbol concentration control).
- Free variables for `quantity_expr` / `setup_skip` belong in the portfolio's `library`
  (a portfolio field, not an engine option).

### No built-in helper fields
Define universe, regime and sizing fields (for example `CanTrade`, `VolRank`, `AboveTrend`) in the portfolio's
`library`, in the data, or in a feature provider. The engine adds no hidden helper fields.
When an equivalent recipe exists, prefer `library=...` plus `engine_options={"use_library_data_block": True}`.
Note: if you use cross-sectional ranks/masks, prefer lagged usage like `MarketCapRank_prev_1` or `VolRank[1]` to avoid lookahead.

### SetupSkip (portfolio risk gating; not the same as entry_setup/exit_rule)
`setup_skip` is evaluated with portfolio state and can reference:
- Exposure state: `NetExp`, `GrossExp`, `LongExp`, `ShortExp`, plus caps like `maxlongnetexposure` / `maxshortnetexposure`
- Symbol/side metadata: `symbol`, `side`, `allow_opposite_same_sym`
- Lightweight portfolio aggregations (count-based):
  - `positionsum(side > 0, symbol)` / `positionsum(side < 0, symbol)` — count open positions for the current symbol
  - `ordersum(side > 0, symbol)` / `ordersum(side < 0, symbol)` — count pending orders for the current symbol
  - `combined(a + b)` — simple wrapper (treated like `(a + b)`)

### Dynamic sizing (quantity_expr)
For advanced sizing, use `quantity_expr` (modern engines) and pass multipliers via engine options:
- Example pattern: quantity depends on `quantity_multiplier` and `max_positions_multiplier`
- Define these in the portfolio's `library`, e.g. `library={"quantity_multiplier": "1.0", "max_positions_multiplier": "1.0"}`

### Cross-symbol aggregation in expressions
The expression language supports cross-universe aggregation calls:
- `#rank(expr)` — rank `expr` across symbols for each date
- `#sum(expr)` / `#avg(expr)` / `#count(expr)` — aggregate across symbols
Use these for breadth/liquidity/rank style filters or regime indicators. Keep them simple and validate/probe.

## Examples

### Momentum Strategy
```python
StrategyConfig(
    name="Momentum",
    side="long",
    entry_setup="(C > MA(20)) & (ROC(5) > 2)",
  exit_rule="(C < MA(10)) | (bars_held >= 10)",
    setup_score="ROC(5)",  # Rank by momentum
    max_positions=5,
    qty_type="percent",
    quantity=0.18,
    indicators=[],
)
```

### Mean Reversion Strategy
```python
StrategyConfig(
    name="MeanReversion",
    side="long",
    entry_setup="(RSI(14) < 30) & (C < BBBOT(20,2))",
    exit_rule="(RSI(14) > 60) | (C > BBMID(20,2))",
    setup_score="-RSI(14)",  # Prefer most oversold
    max_positions=3,
    indicators=[],
)
```

### Breakout Strategy
```python
StrategyConfig(
    name="Breakout",
    side="long",
  entry_setup="C > HHV(H,20)[1]",  # Close above yesterday's 20d high (avoid lookahead)
    exit_rule="C < MA(10)",
    setup_score="MA(V*C,30)",  # Prefer high dollar-volume names
    max_positions=4,
    indicators=[],
)
```

### Crypto Top-N + Breakout (template)
For portfolio crypto strategies, prefer **selection-bias-minimized** Top-N universes when possible:
- **Preferred (dynamic Top-N, rebalanced each bar)**: use a broad universe (e.g., all symbols), then filter by daily cross-sectional liquidity rank with `#rank(...)`.
- **Alternative (static Top-N list)**: use `build_universe_from_data` to get a fixed symbol list for reproducibility/performance. This is computed over a date window and can introduce selection bias.

Dynamic Top-50 by 30d avg dollar volume (rebalanced daily; modern engines):
```python
StrategyConfig(
    name="CryptoBreakoutStop_Top50Dynamic",
    side="long",
    # NOTE: entry decisions are applied next-bar; don't add extra [1] to liquidity rank unless you intend extra lag.
  entry_setup="(C > HHV(H,252)[1]) & (#rank(-MA(V*C,30)) <= 50)",
  entry_stop="HHV(H,252)[1]",
    exit_stop="fill_price - 10 * ATR(7)",
    setup_score="-#rank(-MA(V*C,30))",  # higher-is-better for the allocator (rank 1 -> -1)
    max_positions=10,  # risk cap; independent of Top-50 universe filter
)
```

Example strategy idea (stop entry + ATR stop loss; requires a modern engine such as `photon` or `advanced_fast`):
```python
StrategyConfig(
    name="CryptoBreakoutStop",
  entry_setup="C > HHV(H,252)[1]",     # breakout filter
  entry_stop="HHV(H,252)[1]",          # stop price at yesterday's 252d high
    exit_stop="fill_price - 10 * ATR(7)",   # fixed ATR stop (not true trailing since entry)
    setup_score="MA(V*C,30)",               # rank by 30d dollar volume
)
```

Suggested tool-call sequence (agent workflow):
- Preferred (dynamic universe): run on a broad universe and use `#rank(...)` filters (no symbols_include needed).
- Static universe shortcut (faster): Call `build_universe_from_data` → get `symbols`, then pass `symbols_include=symbols` to `probe_signals` and `run_backtest`.

### Trend Following with Stop Loss
```python
StrategyConfig(
    name="TrendWithStop",
    side="long",
    entry_setup="(C > MA(50)) & (MA(20) > MA(50))",
    exit_rule="(C < MA(20)) | (bars_held >= 100)",  # Example time stop
    max_positions=6,
    qty_type="percent",
    quantity=0.15,
    indicators=[],
)
```

### Mean Reversion (limit entry + stop/target exits; modern engines)
```python
StrategyConfig(
    name="MeanRevLimit",
    side="long",
    entry_setup="RSI(2) < 10",
    entry_limit="C - 0.5 * ATR(3)",          # buy on a pullback
    exit_limit="fill_price * 1.06",          # profit target
    exit_stop="fill_price * 0.93",           # hard stop
    exit_rule="bars_held >= 10",             # time stop fallback
    setup_score="-RSI(2)",
    max_positions=5,
    qty_type="percent",
    quantity=0.18,
)
```

### Breakout Stop Entry (gap-aware levels; avoid lookahead)
```python
StrategyConfig(
    name="BreakoutStop",
    side="long",
  entry_setup="C > HHV(H,252)[1]",      # breakout filter (yesterday's level)
  entry_stop="HHV(H,252)[1]",           # stop price at yesterday's high
    exit_stop="fill_price - 3 * ATR(14)",    # fixed stop (not trailing-high since entry)
    exit_rule="C < MA(50)",
    setup_score="MA(V*C,30)",
)
```

### Portfolio risk gating with SetupSkip (avoid conflicting positions)
SetupSkip runs with portfolio state and can prevent entries even when entry_setup is true:
```python
StrategyConfig(
    name="NoOppositeSameSymbol",
    side="long",
    entry_setup="C > MA(20)",
    exit_rule="C < MA(20)",
    setup_skip="(allow_opposite_same_sym == 0 and (positionsum(side < 0, symbol) + ordersum(side < 0, symbol)) > 0) or NetExp > maxlongnetexposure",
)
```

### Cross-sectional rank + breadth (multi-symbol; modern engines)
Cross-sectional aggregates operate across the universe each day (fast_compile): `#rank/#avg/#sum/#count`.
Example: trade momentum only when breadth is strong, and rank by dollar liquidity:
```python
StrategyConfig(
    name="BreadthLiquidityMomentum",
    side="long",
    # Require >=60% of symbols above MA(200) (breadth computed across universe)
    entry_setup="(#avg((C > MA(200)) * 1.0) >= 0.60) & (C > MA(50))",
    exit_rule="C < MA(50)",
    # Rank by dollar liquidity: highest MA(V*C,30) -> rank 1 by ranking the negative, then invert sign for higher-is-better
    setup_score="-#rank(-MA(V*C,30))",
    max_positions=10,
    qty_type="percent",
    quantity=0.10,
)
```

### QQQ RSI(2) Mean Reversion (yfinance)
```python
PortfolioConfig(
    name="RSI2_QQQ",
    description="Buy QQQ when RSI(2) < 15. Exit when RSI(2) > 50 or C > H[1].",
    data_source="yfinance:QQQ",
    start_date="2005-01-01",
    end_date="2025-12-21",
    strategies=[
        StrategyConfig(
            name="RSI2",
            side="long",
            entry_setup="RSI(2) < 15",
            exit_rule="(RSI(2) > 50) | (C > H[1])",
            setup_score="-RSI(2)",
            max_positions=1,
            qty_type="percent",
            quantity=1.0,
            indicators=[],
        )
    ],
)
```
"""

PORTFOLIO_CONFIG_GUIDE = """
# PortfolioConfig Guide

A PortfolioConfig wraps one or more StrategyConfig objects with portfolio-level settings.

## PortfolioConfig Fields

| Field | Type | Description |
|-------|------|-------------|
| name | str | Portfolio name |
| description | str | Human-readable description |
| strategies | list[StrategyConfig] | List of strategies to run |
## Hard Requirements (avoid validation failures)
- `strategies` must be a **non-empty list** (at least 1 StrategyConfig)
- Each StrategyConfig must have **entry_setup** and **exit_rule**
- If qty_type is "percent" or "fraction", quantity must be **0 < quantity <= 1**
| initial_capital | float | Starting capital (default: 100000) |
| data_source | str | Default data source path |
| start_date | str | Default start date (YYYY-MM-DD) |
| end_date | str | Default end date (YYYY-MM-DD) |
| tags | list[str] | Optional tags for organization |

## Example: Multi-Strategy Portfolio

```python
PortfolioConfig(
    name="DiversifiedMomentum",
    description="Combines momentum and mean reversion strategies",
    strategies=[
        StrategyConfig(
            name="FastMomentum",
      entry_setup="(C > MA(10)) & (ROC(3) > 3)",
      exit_rule="C < MA(5)",
            max_positions=3,
            quantity=0.15,
      indicators=[],
        ),
        StrategyConfig(
            name="MeanRevRSI",
      entry_setup="RSI(14) < 25",
      exit_rule="RSI(14) > 55",
            max_positions=2,
            quantity=0.10,
      indicators=[],
        ),
    ],
    initial_capital=100000,
    data_source="demo_etf",
)
```
"""

COMMON_ERRORS = """
# Common Errors and Solutions

## ValidationError: entry_setup is empty
- **Cause**: Entry expression is missing or whitespace-only
- **Fix**: Provide a valid boolean expression like `C > MA(20)`

## ValidationError: max_positions must be > 0
- **Cause**: max_positions set to 0 or negative
- **Fix**: Use a positive integer (typically 3-10)

## RuntimeError: Unknown indicator: xyz_10
- **Cause**: Usually a typo / unsupported function / invented identifier
- **Fix**: Prefer function forms: `MA(20)`, `ATR(7)`, `HHV(H,252)`, `MA(V,30)`, `MA(V*C,30)`, etc. Avoid inventing new variable names.

## RuntimeError: Division by zero in expression
- **Cause**: Dividing by a variable that can be zero
- **Fix**: Add a guard: `V / (MA(V,20) + 1)` or use conditional logic

## DataError: Symbol filtering removed all symbols
- **Cause**: include/exclude filters left no symbols
- **Fix**: Check your symbol list or universe definition

## Warning: quantity > 1 for percent qty_type
- **Cause**: Using percentage sizing but quantity is > 100%
- **Fix**: For 20% allocation, use `quantity=0.2`, not `quantity=20`
"""

DATA_SOURCES_GUIDE = """
# Data sources (quick guide)

- Preferred default: **flexdata** (local-first parquet/duckdb cache)
  - `data_source="flexdata:SPY,QQQ"` (inline symbols)
  - `data_source="flexdata"` + `engine_options={"symbols_include":[...]}`
  - First-class universe (PIT indices / ranked universes): `engine_options={"flexdata_universe": "sp500", "flexdata_kwargs": {"sync": False, "membership": "filter"}}`
  - Legacy dynamic universe: `engine_options={"flexdata_universe_kwargs": {...}}` (routes to `fd.universe(...)`)
  - Reproducible/offline: `engine_options={"flexdata_kwargs":{"sync": False}}` (requires pre-download)
- Quick/no-setup: `data_source="yfinance:SPY,QQQ"`
- Crypto daily cache: `data_source="binancevision:um"` / `data_source="binancevision:spot"`
- CSV paths: `data_source="/path/to/file.csv"`
"""

ENGINE_OPTIONS_GUIDE = """
# Engine options (quick guide)

- Default engine: `engine="photon"`
- Prefer async runs: `start_run` + `wait_for_run`
- Common knobs:
  - `shared_cash`: bool (portfolio compounding across strategies)
  - `allocator_mode`: "fast" | "realtest"
  - `price_on_market`: "open" | "close"
  - Exposure caps: `max_net_exposure`, `max_gross_exposure`, etc. (+ `exposure_mode`)
"""

RESULTS_INTERPRETATION_GUIDE = """
# Results interpretation (quick guide)

- Key metrics: `TotalReturnPct` (percent), `CAGR`/`ROR` (fraction), `MaxDD` (positive percent),
  `Sharpe`, `ProfitFactor`, `Trades`, `PctWins` (fraction), `MAR`, `Sortino`
- Red flags:
  - `Trades == 0` (likely a broken/too-strict entry)
  - a very large Sharpe ratio on daily bars without clear explanation (often leakage/selection bias)
  - large drawdowns without explicit risk controls
- Always sanity-check with: `probe_signals` + sample trades + equity/drawdown series
"""

def get_compact_context() -> str:
    """Get a shorter context for token-constrained situations."""
    return """
# PhotonTest Quick Reference

## StrategyConfig
- name: str (required)
- entry_setup: str - Boolean expression for entry (e.g., "(C > MA(20)) & (RSI(14) < 30)")
- exit_rule: str - Boolean expression for exit (e.g., "(C < MA(10)) | (bars_held >= 5)")
- setup_score: str - Ranking expression (higher = better)
- max_positions: int - Max concurrent positions
- qty_type: "percent" | "fraction" | "money" | "shares"
- quantity: float - Position size
- indicators: list[str] - optional (advanced_fast infers indicators from expressions)
- entry_limit / entry_stop / exit_limit / exit_stop / quantity_expr: optional (modern engines only)

## Variables
- Price: O, H, L, C, V (use [n] for lookback: C[1] = yesterday)
- Indicators: prefer function forms (rewritten automatically): MA(20), RSI(14), ATR(7), ROC(20), HHV(H,252), LLV(L,20), MA(V,30), MA(V*C,30), BBBOT(20,2)
- Position: bars_held, fill_price, high_since_entry, low_since_entry, close_high_since_entry, close_low_since_entry
- Universe and helper fields: define them in `library=...`; `engine_options={"use_library_data_block": True}` selects RealTest ranks

Tip: if you're unsure what's supported, use the tool get_expression_reference.

## Execution (modern engines)
- Market fills on next bar (default open).
- Stops/limits trigger intraday using H/L. Use `[1]` for breakout levels to avoid lookahead.
- Built-in trailing watermark state is available in exit-side expressions; prefer `high_since_entry` / `close_high_since_entry` over the `trailing_high` alias in new strategies.

## Data sources
- Preferred: `flexdata:SYMA,SYMB` (local cache); `yfinance:SYMA` for quick tests.
- For reproducibility: `engine_options={"flexdata_kwargs":{"sync": False}}` (requires pre-download).

## Interpreting results
- Check: ROR/CAGR, MaxDD, Sharpe, Trades, PctWins, ProfitFactor.
- If Trades==0: fix entry/setup or data source/universe.

## Operators
- Comparison: >, <, >=, <=, ==, !=
- Logical: & (and), | (or), ~ (not) - USE PARENTHESES!
- Example: (C > MA(20)) & (RSI(14) < 30)
"""

STRATEGY_FROM_ENGLISH_PROMPT = """
# Strategy Development Workflow

When a user describes a trading idea in plain English, follow this workflow:

## Step 1: Understand the Idea
- Identify the core trading logic (momentum, mean reversion, breakout, etc.)
- Note any specific indicators mentioned (RSI, MA, volume, etc.)
- Understand entry conditions, exit conditions, position sizing

## Step 2: Map to PhotonTest Syntax
- Convert conditions to expression syntax: `(C > MA(20)) & (RSI(14) < 30)`
- Prefer function forms (`MA(20)`, `ATR(7)`, `HHV(H,252)`) over inventing indicator variable names
- `indicators` list is optional (advanced_fast infers indicators from expressions)
- Set reasonable defaults for max_positions, quantity, etc.

## Step 3: Create and Validate
- Build a PortfolioConfig with StrategyConfig
- Use `validate_portfolio` tool to check for errors
- Fix any issues before running

## Step 3.5: Probe Signals (important)
- Before running a full backtest, ensure the entry signal actually triggers on the dataset.
- If the signal matches 0 bars (or Trades == 0), treat as a failure unless the user explicitly expects 0 trades.

## Step 4: Run Backtest
- Prefer async: `start_run` + `wait_for_run` (avoid tool-call timeouts on large runs)
- Use appropriate data and date range (prefer `flexdata:` when available)
- Analyze results: CAGR, MaxDD, Sharpe, win rate

## Step 5: Iterate
- If results are poor, suggest improvements
- If errors occur, check logs and fix the strategy
- Repeat until satisfactory

## Example Conversation

User: "I want a strategy that buys oversold stocks when RSI drops below 30"

Assistant thinking:
- Type: Mean reversion
- Entry: RSI < 30 (oversold)
- Exit: Need to define - typically RSI recovery or time-based
- Indicators needed: RSI function form

Generated config:
```json
{
  "name": "RSIOversold",
  "strategies": [{
    "name": "RSIOversold",
    "entry_setup": "RSI(14) < 30",
    "exit_rule": "(RSI(14) > 50) | (bars_held >= 5)",
    "setup_score": "-RSI(14)",
    "max_positions": 5,
    "qty_type": "percent",
    "quantity": 0.18
  }]
}
```
"""

DEBUGGING_PROMPT = """
# Debugging Failed Backtests

When a backtest fails or produces unexpected results:

## Common Errors and Fixes

### "Unknown indicator: xyz_N"
- Usually a typo / unsupported function / invented identifier
- Fix: Prefer function forms (`MA(20)`, `ATR(7)`, `HHV(H,252)`, `MA(V,30)`), and avoid inventing new variable names

### "Division by zero"
- Expression divides by something that can be zero
- Fix: Add small constant: `volume / (avg_volume + 1)`

### "No trades executed"
- Most commonly: entry never true, stop/limit prices are NaN, or setup_score always -inf
- Fix: run `probe_signals`, simplify entry rules, and ensure any entry/exit order expression produces valid prices (use supported functions; don’t invent identifiers).

### "All positions rejected"
- max_positions or quantity issues
- Fix: Ensure max_positions > 0 and quantity is reasonable (0.1-0.25 for percent)

### Runtime crashes
- Use `get_run_logs` tool to see detailed error
- Check expression syntax: parentheses, operators

## Iterative Improvement

1. Start simple - one or two conditions
2. Validate before running
3. If no trades, relax entry conditions
4. If too many trades, tighten conditions
5. If poor Sharpe, adjust exit rules
6. If high drawdown, add stop-loss to exit_rule
"""

def get_full_context() -> str:
    """Get the complete strategy context pack for LLM prompts."""
    return f"""
{STRATEGY_SYNTAX_GUIDE}

{DATA_SOURCES_GUIDE}

{ENGINE_OPTIONS_GUIDE}

{PORTFOLIO_CONFIG_GUIDE}

{COMMON_ERRORS}

{RESULTS_INTERPRETATION_GUIDE}

{STRATEGY_FROM_ENGLISH_PROMPT}

{DEBUGGING_PROMPT}
"""

def get_strategy_generation_prompt() -> str:
    """Get focused prompt for strategy generation."""
    return STRATEGY_SYNTAX_GUIDE + "\n\n" + STRATEGY_FROM_ENGLISH_PROMPT

def get_debugging_prompt() -> str:
    """Get focused prompt for debugging."""
    return DEBUGGING_PROMPT

if __name__ == "__main__":
    # Print full context for testing
    print(get_full_context())

