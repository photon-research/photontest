# PhotonTest - Comprehensive Developer Overview & Architecture Guide

Status note (2026-07-17). This is a historical architecture overview. Historical
claims below are not current product claims. For the shipped engine and current
features, see the [documentation index](CURRENT_DOCUMENT_MAP.md).

## 1. Introduction & Core Philosophy

### **1.1. Core Purpose**
`photontest` is a high-performance, multi-asset, multi-strategy backtesting framework designed for quantitative researchers and systematic traders. Inspired by the convenience of RealTest, it provides a powerful, declarative, and Python-native environment for developing, testing, and analyzing complex trading portfolios with full RealTest syntax compatibility.

**Our mission is to build a general-purpose backtesting engine that is:**
- **Blazingly Fast**: Capable of backtesting complex portfolios over decades of data in seconds.
- **Elegant & Convenient**: A simple, declarative API for defining strategies and portfolios.
- **Completely Extensible**: A pure framework that allows users to inject ANY custom logic, indicators, and variables.
- **Institutionally Robust**: Built with professional software engineering practices for long-term stability and maintainability.

### **1.2. Design Philosophy**
The framework is built on a **two-layer architecture** to achieve both extreme performance and user convenience, guided by several core principles.

#### **Two-Layer Architecture:**
1.  **Engine Layer (Low-Level)**: A blazingly fast, Numba JIT-compiled core that operates exclusively on numpy arrays. This layer is responsible for the event loop, state management, order execution, and performance-critical calculations.
2.  **Interface Layer (High-Level)**: An elegant, declarative Python API that users interact with. This layer acts as a "compiler," translating user-defined strategy objects and pandas DataFrames into raw numpy arrays required by the high-performance engine. Recent improvements add aligned matrices for portfolio selection and precomputed arrays for advanced orders.

#### **Core Principles:**
-   **Declarative over Imperative**: Users declare the *rules* of their strategies (e.g., `entry_setup = 'C > MA(C, 50)'` or `entry_setup = 'Close > MA(Close, 50)'`), not the event loop itself. This makes strategies easier to read, write, and maintain.
-   **Vectorize First, Loop Last**: All non-path-dependent calculations (indicators, signals) are pre-computed in a vectorized manner. The fast Numba loop only handles path-dependent logic (e.g., `bars_held`, `fill_price`), which is the primary bottleneck.
-   **Strategy logic**. PhotonTest provides the syntax (for example `if()`, `Extern()`, and `#rank()`) and the execution engine. The strategy defines custom eligibility and ranking rules.
-   **RealTest Compatibility**: Full case-insensitive support for RealTest-style column names and expressions (`Open`/`open`/`OPEN` → `O`, `Close > MA_20` works alongside `C > ma_20`).

---

## 2. High-Level Architecture

The data flow in `photontest` is designed for performance and clarity, moving from high-level user definitions to low-level high-performance execution.

**Architectural Flow:**

```
[User Input: Multi-Symbol DataFrame]
           │
           ▼
[Interface Layer: Strategy & Portfolio Objects]
           │
           ▼
[Data Preparation & "Compilation"]
   - Vectorized Indicator Calculation
   - User Variable Injection
   - Signal Array Generation (aligned matrices for portfolio selection)
   - Precomputed arrays for `setup_score`, `entry_limit`, and `entry_stop` when applicable
           │
           ▼
[Engine Input: Raw Numpy Arrays]
   - (OHLCV, Indicators, Signals, Custom Vars)
           │
           ▼
[High-Performance Engines]
   - Iterates bar-by-bar (arrays-only hot path)
   - Vectorized candidate selection (optional)
   - Manages state (positions, equity)
   - Executes advanced orders (entry/exit limit/stop) with identical semantics
   - Applies per-strategy and portfolio constraints
           │
           ▼
[Engine Output: Raw Results]
   - (Trades List, Equity Curve Array)
           │
           ▼
[Results Layer: Metrics & Visualization]
   - Performance metrics calculation
   - Professional charts and dashboards
```

---

## 3. Project Structure

The project is organized into logical modules, separating the core framework from user-facing examples and tests.

-   `photontest/`: **Core framework source code.**
    -   `data.py`: Data loading and preparation utilities.
    -   `engine/indicators.py`, `indicators_v2.py`: Vectorized technical indicator calculations (one indicator library).
    -   `strategy.py`, `enhanced_strategy.py`, `strategy_base.py`, `advanced_strategy.py`: The current modern strategy-authoring hierarchy. `portfolio_strategy.py` remains a legacy compatibility wrapper.
    -   `expression_evaluator.py`: The core engine for parsing and evaluating declarative string expressions. It provides the unified `safe_evaluate_expression` entry point.
    -   `expression_functions.py`: Implements support for functions like `if()`, `min()`, `max()`, and `round()`.
    -   `column_mappings.py`: Manages case-insensitive column names for RealTest compatibility (`Close` -> `C`).
    -   `offset_syntax.py`: Implements the generalized lookback system, allowing dynamic `variable[N]` offset syntax for any variable or function (e.g., `C[5]`, `MA(C,20)[2]`).
    -   `aggregation_functions.py`: Implements cross-symbol aggregation syntax (`#rank`, `#sum`).
    -   `shared_cache.py` / `indicators_v2.py`: Provide shared data and generic indicator matrices (OHLCV‑based, domain‑agnostic) for arrays-first engines.
    -   `fast_compile.py` / `expr_analysis.py`: Compile strategies into aligned matrices (`entry_signals`, `setup_scores`, `entry_limit`, `entry_stop`) and analyse expression dependencies.
    -   `engine/`: The Photon V3 compiled engine for DSL and target-position strategies.
    -   `engine/python_portfolio.py`: `run_backtest_protocol`, Python strategies (order hooks and target mode) on the same engine.
    -   `engine_advanced_fast.py`: The stable public DSL entry point, routing to Photon V3.
    -   `runner.py`: Lightweight helper surface; any remaining portfolio-engine execution path is explicit legacy compatibility.
    -   `strategy_registry.py`: Legacy registry wrapper surface for portfolio-era multi-strategy coordination.
    -   `cross_strategy.py`: Legacy wrapper-engine surface; pure `Extern()` parsing now lives in `extern_parser.py`.
    -   `custom_variables.py`: The registry for user-defined indicator functions.
    -   The legacy RealTest helper module `realtest_helpers.py` was removed on 2026-11-16. The `with_realtest_helpers` and `use_legacy_helpers` options are gone (True is an error). Define `CanTrade`, `VolRank`, breadth and regime names in the Library, the data or a feature provider.
    -   `realtest_evaluation.py`: Evaluation helpers for comparing PhotonTest runs with RealTest exports (TWEQ/PnL/exposure CSVs and tradelists). It can build synthetic `results` dicts from RT equity series, compute PT-style metrics for both RT and PT, normalize tradelists, and generate aligned RT vs PT stats tables.
    -   `metrics/`: A comprehensive module for calculating 45+ RealTest-compatible performance metrics (`MetricsCalculator`, `PortfolioReport`, portfolio aggregations).
    -   `charts/`: A professional, Plotly-based visualization module for creating interactive performance dashboards and charts, including shared-cash portfolio equity and optional TWEQ / RT-style per-strategy curves.
-   `tests/`: **The complete test suite.**
    -   Over 80+ test files developed using a TDD methodology to ensure correctness and stability.
-   `examples/` & `notebooks/`: **User-facing examples and demonstrations.**
    -   These directories contain a wealth of examples showing how to use the framework, from simple strategies to complex, multi-strategy crypto portfolios. **This is where business logic lives.**
-   `data/`: Sample data files for testing and examples.
-   `pyproject.toml`: Modern Python project configuration and dependencies.
-   `SETUP.md`: Development environment setup.
-   `docs/COMPREHENSIVE_OVERVIEW.md`: This document.

---

## 4. Detailed Component Analysis

### **4.1. Data Layer (`data.py`)**
-   **Responsibility**: Loading and preparing data from various sources into a standardized format.
-   **Core Data Structure**: `pandas.DataFrame` with a `MultiIndex` of `(date, symbol)`.
-   **Features**:
    -   `load_flexdata()`: Loads data from the local PhotonData store and normalizes to PhotonTest contract (`(date,symbol)` + `O,H,L,C,V`). Recommended default for new research workflows.
        -   Key controls: `start`, `end`, `timeframe`, `market`, `realtime`, `universe` (first-class, routes to `fd.get(universe=...)`), `universe_kwargs` (legacy, routes to `fd.universe(...)`), plus passthrough PhotonData kwargs.
        -   Contract hardening: enforces `stack=True`, requires MultiIndex output, validates required OHLC columns, and fills missing volume with `0`.
        -   Supports both explicit symbols and dynamic universes (`fd.universe(...)` path).
    -   `load_yfinance()`: Loads data for stocks, ETFs, and crypto from Yahoo Finance.
    -   `load_crypto_csv()`: High-performance loader for multi-symbol CSVs (e.g., Binance futures data).
    -   `prepare_multiindex_data()`: Converts single-symbol DataFrames into the required MultiIndex format.

### **4.1.1. GUI data-source controls (including PhotonData)**
-   In GUI runs (`photontest.app_services.adapters.photontest_adapter`), PhotonData source strings (prefix `flexdata`) are supported directly:
    -   `flexdata:SPY,QQQ` (explicit symbols), or `flexdata` + `engine_options.symbols_include`.
    -   `engine_options.flexdata_timeframe`, `engine_options.flexdata_market`, `engine_options.flexdata_realtime`.
    -   `engine_options.flexdata_kwargs` and `engine_options.flexdata_universe` (first-class PIT/index/ranked universes) / `engine_options.flexdata_universe_kwargs` (legacy) for advanced PhotonData routing.
-   Date filtering is timezone-safe; when `end_date` is date-only (`YYYY-MM-DD`), the full end day is included (important for intraday bars on the end date).

### **4.2. Strategy Framework (`strategy.py`, etc.)**
-   **Responsibility**: Provide a declarative API for users to define trading logic through a class hierarchy.
-   **Class Hierarchy**:
    1.  `Strategy`: The base class for simple signal-based strategies.
    2.  `EnhancedStrategy`: Adds support for position state variables (`bars_held`, `fill_price`), slippage, and multiple quantity types.
    3.  `StrategyBase`: Current neutral shared layer for `MaxPositions`, `SetupScore`, and related ranking fields.
    4.  `AdvancedStrategy`: The current public advanced class, adding order expressions and inheriting the shared ranking semantics from `StrategyBase`.
    5.  `PortfolioStrategy`: Legacy compatibility wrapper retained behind the explicit legacy namespace.

### **4.3. Expression Engine (`expression_evaluator.py`, `expression_functions.py`, etc.)**
-   **Responsibility**: Safely parse and evaluate user-defined string expressions with high performance. This engine is the heart of the declarative API.
-   **Core Components**:
    -   **`expression_evaluator.py`**: The unified evaluation entry point (`safe_evaluate_expression`) that handles type safety and coordinates all other expression features.
    -   **`expression_functions.py`**: Implements functions like `if()`, `min()`, `max()`, and `round()`.
    -   **`offset_syntax.py`**: Implements the generalized lookback system, allowing dynamic `variable[N]` offset syntax for any variable or function (e.g., `C[5]`, `MA(C,20)[2]`).
    -   **Sequence Pattern Recognition**: The evaluator can detect multi-bar sequences like `C[1] < C[2] < C[3]`.
    -   **`custom_variables.py`**: The registry for user-defined indicator functions. User variables are supplied through the supported strategy/data context.

### **4.4. RealTest Compatibility Layer (`column_mappings.py`)**
-   **Responsibility**: Provide seamless RealTest compatibility by supporting case-insensitive column names and expressions.
-   **Features**:
    -   **Column Synonyms**: `Open`/`open`/`OPEN` → `O`, `Close`/`close`/`CLOSE` → `C`, etc.
    -   **Expression Normalization**: Automatically converts `Close > MA_20` to `C > ma_20` for internal processing.
    -   **Context Enhancement**: Adds all case variants to evaluation contexts, making `Open`, `OPEN`, and `open` all available.
    -   **Indicator Support**: Technical indicators are available in multiple cases (`RSI`/`rsi`, `MA_20`/`ma_20`).
    -   **Generalized Array Notation**: `Close[1]`, `Close[5]`, and `HIGH[10]` are all supported with any offset period.
    -   **Backwards Compatibility**: Existing PhotonTest strategies using `O, H, L, C` continue to work unchanged.

### **4.5. Backtesting Engines (`engine_*.py`)**
-   **Responsibility**: Execute the backtest loop with maximum performance, based on a "NumPy-only" contract for speed.
-   **Implementations**:
    -   `engine/` (**Photon V3**): The compiled engine for DSL and target-position strategies.
    -   `engine/python_portfolio.py`: Python strategies on the same engine (`run_backtest_protocol`).
    -   `engine_advanced_fast.py`: The stable public name for the Photon V3 DSL entry point.

#### **Engine names**

| Strategy contract | Entry point | Runtime |
|-------------------|-------------|---------|
| Declarative DSL | `run_backtest_advanced_fast(...)` | Photon V3 |
| Python order hooks | `run_backtest_protocol(...)` | Python protocol runtime |

- **Python strategies**: use `run_backtest_protocol(...)` (separate entrypoint)

**Python examples:**

```python
res = run_backtest_advanced_fast(strategies, df, initial_capital=100000.0)
```

See [`docs/reference/ENGINE_ARCHITECTURE.md`](reference/ENGINE_ARCHITECTURE.md) for the full engine architecture.

### **4.6. Portfolio Coordination & Risk Management**
-   **Responsibility**: Manage multiple strategies, portfolio-level constraints, and inter-strategy communication.
-   **Core Components**:
    -   **`strategy_registry.py`**: Legacy registry wrapper for portfolio-era coordination and state tracking.
    -   **`cross_strategy.py`**: Legacy wrapper-engine surface. Current parser-only imports should use `extern_parser.py`; `CrossStrategyEngine` is an explicit legacy compatibility surface.
    -   **`aggregation_functions.py`**: Implements the cross-symbol aggregation syntax (`#rank`, `#sum`, `#avg`) for portfolio-wide analysis within expressions.
    -   **`runner.py`**: Parallel orchestration for independent strategies (no Extern dependencies) with deterministic result collection.

---

## 5. Development & Testing Principles

-   **Test-Driven Development (TDD)**: Every framework capability is developed with a comprehensive test suite first. The `tests/` directory contains over 80+ test files, ensuring correctness, stability, and reliability.
-   **Framework Purity**: The core framework contains **zero business logic**. It provides the engine and syntax; users provide the trading insights. This is enforced by `tests/test_framework_purity.py`.
-   **Performance First**: All core components are designed for high performance, using vectorized operations and Numba JIT compilation for critical paths. Performance tests are included for key features.
-   **Elegant & Maintainable Code**: The project is built for long-term usage with a clean, modular architecture, following Python best practices.

---

## 6. Metrics & Visualization (`metrics/`, `charts/`)

### **6.1. Performance Metrics (`metrics/`)**
The framework provides a comprehensive suite of 45+ performance metrics, calculated by the `photontest.metrics` module. The design is inspired by RealTest to provide familiar and robust analytics.
-   **Overall Metrics**: Total Return %, Annualized Return (ROR), Volatility.
-   **Risk Metrics**: Sharpe Ratio, Sortino Ratio, Calmar Ratio, Max Drawdown %, Ulcer Index.
-   **Trade Metrics**: Total Trades, Win Rate %, Profit Factor, Expectancy, Average Win/Loss %.
-   **Advanced Ratios**: K-Ratio, R-Squared, Information Ratio.

### **6.2. Professional Charts (`charts/`)**
The `photontest.charts` module provides a suite of professional, interactive visualizations built on **Plotly** for analyzing backtest results.
-   **`create_dashboard()`**: A one-line function to generate a comprehensive performance dashboard.
-   **Equity Curves**: Portfolio and individual strategy equity curves with benchmark comparison.
-   **Drawdown Analysis**: Underwater plots showing drawdown periods and depth.
-   **Returns Analysis**: Daily/monthly returns distribution heatmaps and normality plots (Q-Q).
-   **Trade Analysis**: PnL distribution, hold period analysis, and win/loss breakdowns.
-   **Portfolio Analysis**: Strategy correlation heatmaps and risk-return scatter plots.

---

## 7. Development Roadmap

The core framework is **95%+ complete**. Most RealTest syntax and functionality are fully implemented.
The default engine is now **Photon (V3)** under `photontest/engine/`.

### Completed
-   ✅ **Generalized Lookback System**: `C[N]` syntax is **complete**.
-   ✅ **Cross-Symbol Aggregations**: `#rank`, `#sum`, `#avg` syntax is **implemented**.
-   ✅ **Multi-Bar Sequence Syntax**: `C[1] < C[2]` syntax is **implemented**.
-   ✅ **Constraint Integration**: `SetupSkip` and `NetExp` framework is **implemented**.
-   ✅ **Organizational Syntax**: `StatsGroup`, `Template`, `Library` sections are **implemented**.
-   ✅ **engine_advanced_fast**: V1 production engine — single-pass, multi-strategy, arrays-only with unified allocator.
-   ✅ **Photon V3 engine**: Default engine — modular, fast, feature-complete multi-strategy engine with FlatExpr runtime, working orders, and cross-sectional library ops.

### Implemented: RealTest Feature Parity (Phases A-G)
See the [engine architecture](reference/ENGINE_ARCHITECTURE.md) for the current engine.

**Completed phases:**
- ✅ **Phase A** — Per-strategy slippage AST, per-fill-type slippage, commission model, working order priority (creation/score), price rounding, EntrySkip, qty modes (ceil/round/floor), qty_min, qty_lot_size.
- ✅ **Phase B** — Exposure groups (B.1), MaxSameCat categories (B.2), dollar investment caps (B.3), per-bar entry caps (B.4), StatsGroup exited-this-bar mode (B.5).
- ✅ **Phase C** — MTM exposure use prev close (G.5), exit-before-allocation (C.1), StrategyScore cross-strategy ranking (C.2), SetupScore sort direction for shorts (C.3), MaxPerTurn (C.4), stage-cap-to-free-slots (C.5), integrated `selector_mode="realtest"` allocator with Reduce (C.6+C.7).
- ✅ **Phase D** — Per-strategy allocation weights (D.1), StrategyEquity/StrategyDrawdown runtime vars (D.2), alloc_base_mode (D.3), alloc_minus_orders (D.4), CashInOut/FeesInOut time-series (D.5).
- ✅ **Phase E** — Partial exits via exit_qty_ast (E.1), stop/limit partial qty (E.2), tracker strategies (E.4). *Deferred: E.3 Pyramiding.*
- ✅ **Phase F** — Signed target-position mode supersedes the retired Photon-only
  DynamicSizing path: full adds, trims, flattening, shorts, reversals, shared constraints,
  accounting, and additive rebalance records.
- ✅ **Phase G** — T.Profit/T.BarsHeld runtime vars (G.1), dividend processing (G.2), MTM exposure prev close (G.5). *Deferred: G.3 FuturesMargin, G.4 Multi-Currency.*

---

## 8. Advanced Engine Options (behavioural flags)

The DSL engine entrypoint (`run_backtest_advanced_fast`) accepts `options: Dict[str, Any]` that controls execution semantics and runs Photon V3.

**Important:** Many option keys are **engine-specific**:

- Photon/V3 (default) uses keys like `selector_mode` and `liquidate_on_end`.
- The V1 engine and its V1-only options (`rt_working_orders_mode`, `rt_qty_round`) were removed on 2026-07-30.

Use [`docs/reference/ENGINE_OPTIONS_QUICK_REF.md`](reference/ENGINE_OPTIONS_QUICK_REF.md) as the canonical option index (it has a dedicated Photon section).

### **8.1. RealTest compatibility bundle**
Use `full_rt_compatibility=True` to apply a bundle of RealTest-oriented defaults in `engine_advanced_fast.py` (while still allowing explicit overrides). This is intended for reconciliation work and for live-trading-like “place all day orders upfront” workflows.

Key defaults set by `full_rt_compatibility` (as of 2026-02):
- `allocator_mode="realtest"` (production RT-parity allocator; the old spellings `"realtest_like*"` are an error since 2026-11-17)
- `rt_maxsetups_model_v2=True` (RT-style MaxSetups staging workflow)
- `rt_selection_mode="sequential"`, `rt_max_per_turn=99` (“top-to-bottom” script order selection)
- `entry_require_flat_prev_close=False` (RT timing: at-open exits then entries; allows exit-at-open → re-entry same bar)
- `rt_rank_mode="realtest"` (RT cross-sectional `#rank` semantics)

Since 2026-11-16, `full_rt_compatibility` no longer turns on the legacy RealTest helpers or RealTest-source normalization of strategy and Library text. It keeps its other effects: entry-time defaults, the `allow_multi_strategy_same_symbol` default and SetupSkip exposure-guard stripping under the realtest selector.

### **8.2. Key flags (especially RealTest-relevant)**

-   `allocator_mode`: `"fast"` (default), `"realtest"`.
    -   `"fast"`: simple, stable allocator intended to preserve existing PhotonTest behaviour.
    -   `"realtest"`: RT-parity allocator (setup selection turns, exposure bookkeeping, StatsGroup/Combined caps, dynamic sizing helpers, and RT-style workflow).
    -   `"realtest"` (and `full_rt_compatibility`) switch a bundle: `selector_mode="realtest"` and
        `allow_multi_strategy_same_symbol=True` unless set, RealTest entry-time defaults (no EntryTime: next_open
        market, intraday limit/stop) and full-lookback limit/stop entry prices. Each run lists what it switched in the
        resolved option and result key `realtest_bundle`.
    -   Removed 2026-11-17: `"realtest_like_v2"`, `"realtest_like"`, `"realtest_like_experimental"` are an error that
        names `"realtest"`.
-   `shared_cash`: `bool`, default `False`.
    -   When `True`, strategies draw from a single portfolio cash pool; when `False`, each strategy runs with its own cash bucket.
    -   Used heavily in RealTest‑style multi‑strategy portfolios.
-   `price_on_market`: `"open"` (default) or `"close"`.
    -   Controls which price is used for *market* orders (entries and exits) in the fast engine.
    -   RealTest/`engine_advanced` semantics correspond to `"open"` market fills.
-   `gap_aware_exits` was removed (2026-11-18): a stop or limit exit whose level the open gaps through always fills
    at that open. `True` is accepted and dropped; `False` is an error.
-   `allow_opposite_same_sym`: `bool`, default `False`.
    -   Controls whether long and short positions on the same symbol may coexist across strategies.
    -   RealTest scripts typically use `1` (`True`) under `use_new_settings`.
-   `exposure_mode`: `"absolute"` (default) or `"weight"` (v2).
    -   `"absolute"`: `max_*_exposure` values are interpreted in currency units.
    -   `"weight"` (used by RealTest‑style portfolios): `max_*_exposure` values are interpreted as fractions of combined equity (e.g. `max_long_net_exposure = 1.0` ≈ “no more than 1× equity net long”).
-   `max_net_exposure`, `max_long_net_exposure`, `max_short_net_exposure`, `max_gross_exposure`:
    -   Portfolio-level exposure caps are enforced by the engine allocator; live scheduled batches additionally apply their configured order-count limit.
    -   Under `"weight"` mode, these are interpreted as weights; under `"absolute"`, they are raw currency caps.
-   `strategy_groups` / `group_caps`:
    -   `strategy_groups`: map strategy names to group labels, such as `"Breakout"` to `"TrendGroup"`.
    -   `group_caps`: per-group maximum active positions, such as `"TrendGroup": 5`.
    -   Used to approximate RealTest `StatsGroup` / `MaxSameSym` behaviour (basic counts).
-   `stats_groups` / `exposure_groups` (v2):
    -   `stats_groups`: RealTest-style symbol caps per group via `max_same_symbol`, as in `"TrendGroup": {"members": ["Breakout"], "max_same_symbol": 1}`.
    -   `exposure_groups`: optional group‑specific LongExp/ShortExp/NetExp/GrossExp caps for arbitrary strategy groups (e.g. MR, TREND, longs, shorts, Combined) in the v2 allocator.
-   `risk_multipliers`: `Dict[str, float]` injected into `risk_manager.risk_config`:
    -   Names like `quantity_multiplier`, `max_positions_multiplier`, `long_limit_mult`, `short_limit_mult`, etc. become available to `quantity_expr` / `setup_skip` expressions.
    -   RealTest‑style quantity expressions rely on this to pick up dynamic volatility and universe‑size multipliers.
-   `library` (v2): `Dict[str, scalar]` of RealTest‑style Data/Library variables (e.g. `allow_opposite_same_sym`, `basemaxexposure`, `global_volatility_multiplier`).
    -   Injected into the SetupSkip evaluation context so expressions can reference these free variables in a portfolio‑level way without hardcoding them in the engine.

-   Working orders: there is one mode (0.10.0). During setup selection only the available slots are accepted; rejected setups never become working orders.
    -   RealTest docs explicitly state that **constraints are applied to the setup list before processing any fills**, and that **limit/stop setups count against constraints even if unfilled**.

-   `entry_require_flat_prev_close`: `bool`.
    -   When `True`, rejects candidates that were active at the prior close (`active_prev_close`). This is stricter than RT’s documented at-open exit→entry timing and is primarily a safety/research knob.

-   `rt_price_round_field`: optional per-symbol/per-bar instrument tick matrix.
    -   Positive finite values apply RealTest-style nearest-step `PriceRound` to scheduled entry stop/limit prices before trigger evaluation and to modeled trade prices after slippage. Missing or invalid values supply no instrument rounding step; authored strategy `PriceRound` and other configured rounding still apply.
    -   Strict trigger qualification uses exact ordering unless an authored or explicit instrument lattice proves equivalence. It does not use a global epsilon or infer a tick from an isolated row.
    -   Broad OHLC snapping is not supported because it creates false fills when the upstream formula or metadata differs.

-   `qty_round_step`: float step (e.g. `1`, `10`, `0.1`), default `0.0`.
    -   RTS import maps uniform scalar `QtyRound` here and uses `1.0` when omitted. Mixed or expression-based values remain on their owning strategies. RealTest’s `QtyRound` is a **step interval** and quantities are truncated down.
    -   Note on RealTest Templates: `Template:` blocks do not apply unless a strategy explicitly includes them via `Using:`. If a script intends `QtyRound:0` via a template, it must be inherited.

These flags are designed to keep the **default** behaviour close to `engine_advanced` and RealTest, while allowing more conservative/gap‑aware or research‑oriented variants when explicitly enabled.

---

## 9. Getting Started for Developers

1.  **Environment Setup**:
    ```bash
    # Create the standard virtual environment
    python -m venv .venv
    # Activate the environment
    source .venv/bin/activate
    # Install all dependencies
    pip install -e ".[dev,notebook,plot]"
    
    # For development and testing, always use the virtual environment:
    source .venv/bin/activate
    # If packages are missing, install them in the virtual environment:
    pip install <package_name>
    ```
2.  **Run Tests**:
    ```bash
    pytest tests/
    ```
3.  **Explore Examples**:
    -   `examples/`: Contains simple, focused strategy examples.
    -   `notebooks/`: Contains comprehensive, end-to-end demonstrations like `crypto_portfolio_demo.py`.

**This document provides the complete context needed to understand, maintain, and extend the PhotonTest framework for long-term institutional success.** 🚀


## Development Guidelines

### Adding New Features

1.  **Test-First Approach**: Write tests before implementation.
2.  **Maintain Engine Parity**: Ensure Python and Numba engines behave identically (where applicable).
3.  **Framework Purity**: Keep all business/trading logic out of the core framework. The framework provides syntax and execution; the user provides the logic.
4.  **Performance Awareness**: Profile and optimize critical paths, especially within the engine layer.

### Code Organization

-   **Keep engines lean**: Core logic should be minimal and fast, operating only on NumPy arrays.
-   **Separate concerns**: Data loading, signal generation, execution, and analysis are distinct layers.
-   **Documentation**: Update this file when adding major components.

## Performance Characteristics

### Current Benchmarks and Optimizations

-   Recent optimizations reduced the portfolio hot path substantially:
    -   O(1) date indexing via prebuilt `date_to_idx` maps (no per-bar `np.where`).
    -   Precomputed per-strategy arrays: `entry_limit_prices`, `entry_stop_prices`, and `setup_scores`.
    -   Vectorized candidate selection using aligned 2D matrices `(n_dates, n_symbols)` for `entry_signals`, `setup_scores`, and `C` with a per‑day top‑K ranking step. Toggle via `vectorized_selection=True`.
-   A lightweight parallel runner is available for independent strategies: `photontest.runner.run_portfolio_strategies_parallel` (process or thread executor; respects Extern() if disabled).
-   Example benchmark harness: `examples/legacy/benchmark_vectorized_portfolio.py`.
-   Indicative synthetic timing (dev box, Python-only): 20×600 symbols×days ≈ 12.6s; 40×600 ≈ 26.4s (vectorized path). Scaling is close to linear in symbol×days. Advanced order usage introduces modest overhead (+10–30%).

## Future Architecture Evolution

### RealTest Feature Parity (Implemented)
Phases A-G are implemented (see Section 7). Remaining deferred items: E.3 Pyramiding, G.3 FuturesMargin, G.4 Multi-Currency.
116 engine guardrail tests covering all feature phases. Backward compatibility verified via determinism tests.

### Driver Runtime Follow-Through (Current)
The default Photon engine already uses a Python bar loop plus Numba sub-kernels rather than a fully pure-Python runtime.
Recent checked-in profiles show the remaining warmed hotspot family sits in the driver runtime cluster (`run_simulation`, `_strategy_runtime_snapshot`, `_eval_intrabar_exits`, `_eval_exit_level`) rather than in generic compile/setup work.
That means the next sensible performance work is profiling-led driver/runtime reduction on the current engine, with any broader Numba migration treated as an opt-in experimental path that keeps the existing engine as the oracle for parity.

### Live trading layer (PhotonLive Pro, separate product)

Live and paper trading is PhotonLive Pro, a separate paid product with a free
trial that installs on top of this repository. It runs the dedicated-account
scheduled-batch product: one deployment and one writer per broker account,
multi-sleeve netting and the same engine as the backtest. Its docs ship with it.
This repository's `photontest -orders` writes an order sheet and never sends an
order.

This architecture provides a solid foundation for building a comprehensive, high-performance backtesting framework while maintaining simplicity and correctness.

---

## V1 Engine Status (Legacy)

The `engine_advanced_fast.py` engine is implemented and used in production experiments (for example, RealTest portfolio recreations).

Key properties:
-   Single pass over dates for all strategies with arrays-only state and a unified allocator for per‑strategy, per‑group, and portfolio limits.
-   Uses `SharedDataCache` and `IndicatorCacheV2` (float32 matrices where appropriate); expressions are compiled once via `fast_compile.py` into aligned matrices for `entry_signals`, `setup_scores`, `entry_limit`, and `entry_stop`.
-   Runs a multi-strategy loop with optional shared‑cash view and support for `SetupSkip`, `NetExp`, StatsGroup‑style caps, and optional group exposure caps.
-   Aims for RealTest-style semantics (EntryTime=NextOpen/Intraday, BarsHeld/time exits, one‑day advanced orders) while maintaining parity with `engine_advanced` on core order and position handling.
-   The allocator behaviour is intentionally pluggable (via options) so that we can experiment with more RealTest‑like selection/capacity rules without breaking the existing fast, vectorized behaviour. The `realtest_like_v2` allocator mode provides a dedicated path for closer RealTest semantics (script‑order `strategy_top_bottom`, StatsGroup symbol caps, NetExp/SetupSkip gating, weight‑based exposure caps, and RealTest‑style helper matrices).
