# PhotonTest Engine Architecture

Date: 2026-11-07

Photon V3 is the only PhotonTest engine. Run it with `pt.run_backtest`;
`pt.run_backtest_advanced_fast` is an older name of the same function. `engine="advanced_fast"` is a
deprecated alias, not a second engine. Omit `engine` in new configuration. Requests for the removed V1/V0
engines raise the migration error described by the options validator.

## Quick reference

| Surface | Current state |
| --- | --- |
| Backtest engine | Photon V3, selected by omission or the supported Photon alias |
| Engine entry point | `photontest.engine.run.run_backtest` |
| Backtest core | `core`: Rust by default for research backtests; Python is the reference and the whole-run fallback ([Rust core](#rust-core)) |
| Public Python function | `pt.run_backtest` (older name: `run_backtest_advanced_fast`), routed to V3; only the `engine="advanced_fast"` alias is deprecated |
| GUI | PhotonDesk |
| Protocol strategies | Adapter/runtime surface for Python strategies, not a second selectable engine |
| V1/V0 bodies | Removed 2026-07-30 |
| V2 | Retired as an engine; the indicator library remains only where V3 imports it |

```python
from photontest.engine.run import run_backtest

result = run_backtest(strategies, data, initial_capital=100000.0)
```

## V3 feature summary

The V3 path has a Python bar loop, compiled expression and indicator kernels, and a compiled bar core for eligible simulations. These implementations share the V3 engine contract; code availability and targeted parity coverage do not establish universal loop/core parity or deployed use.
Its current surface includes:

- DSL compilation, FlatExpr evaluation, cross-sectional operators, multi-timeframe
  expressions, RealTest helper functions, dynamic quantities, and Python strategy
  protocol adapters.
- Working orders with explicit creation-time and fill-time modes, RealTest turns and
  scheduling, next-open default exit timing, gap-aware exits, liquidate-on-end,
  slippage, and exposure/cash limits.
- A caller-owned aggregate StatsGroup capacity book. Compiled finite caps enable the
  book; the `rt_group_caps` option is provenance, not the enable switch. The single
  book is updated through `reserve_stats_group_cap`, `adjust_stats_group_cap`, and
  `release_stats_group_cap` across main allocation, materialization retry, re-entry,
  dynamic sizing, and same-symbol adds. Zero-share and released contributions do not
  remain as occupants.
- Formula commissions selected by `fee_model=commission`. The `commission` AST is
  compiled once and evaluated at the `_commission_for` fill chokepoint as a signed
  account-currency amount; global fixed/rate fields and per-strategy entry/exit rate
  overrides remain supported. The stock-local `BarsHeld` commission surface uses the
  symbol's valid-bar ordinal, including the sparse frozen RealTest row.
- Runtime state and allocator traces for `bars_held`, `fill_price`, `NetExp`,
  `core_pnl`, `cash`, `equity`, position count, pending count, capacity decisions,
  and economic-session provenance.

## Strategy equity reporting

In a shared cash account, runtime `StrategyEquity` and the gross attribution curve
retain realized and unrealized position PnL before commissions and carry. The
public `equity_curve_alloc_net` subtracts that owner's commissions and includes
its signed position cashflows: funding, separate dividends, financing and futures
roll costs. Each cashflow is attributed when charged, including while positions
remain open. Separate strategy cash curves already include these flows; trackers
observe their own carry analytically without charging the account.

Account balance interest and external cash/fee flows remain account-owned. Trade
PnL and runtime allocation/statistics retain their existing basis; optional
per-trade funding/roll attribution remains separate from the equity repair.

## Capital sizing

`capital_factor` and `fixed_sizing_capital` alter the capital references used for
position sizing, buying-power budgets, equity-relative exposure caps, and runtime
`Equity` expressions. A factor scales each reference independently; fixed mode uses
the configured constant for each reference. The two modes are mutually exclusive
when the factor is non-default. Omitted options and `capital_factor=1.0` are
inactive and preserve the existing engine behavior.

This is deliberately separate from the ledger. Cash, positions, PnL, fees, interest,
persisted state, and runtime `Cash` stay raw. Runtime `StrategyEquity` also stays raw
per sleeve; capital sizing is supported through account `Equity`, not a scaled
per-strategy attribution. Active sizing has a ruin guard: real equity at or below
zero blocks new exposure, including non-percent quantity paths, while exits remain
permitted. The engine does not model exchange or broker liquidation, so levered
backtests can overstate tail survival. Live applies the setting to newly planned
orders only; existing positions are not force-resized and converge as positions turn
over.

## RealTest timing and known bug closure

The engine fixes below cover RealTest-style timing for sparse symbols and
intraday stops.

- Bug 39, stock-local BarsHeld for sparse symbols: **FIXED 2026-07-31**.
- Bug 40, prior-bar intraday exit-level formulas: **FIXED 2026-07-31**.
- Bug 41, timed stop/limit over-fire: **FIXED 2026-07-31**.

The default `ExitRule` timing is `next_open`; `this_close` and `next_close` remain
explicit alternatives. Bug 43 is closed as of 2026-09-02: parity probes derive
BarNum from fixture dates.

## Canonical research optimization

Photon V3 is also the only engine used by the canonical research surfaces. The optimizer,
walk-forward code, CLI, and PhotonDesk services are orchestration and persistence layers.

- `photontest/research/scan.py` owns the Photon-native regular research Scan. It reuses
  expression preparation, indicators, library resolution, and matrix evaluation; it is a data
  query and never creates orders.
- `photontest/research/optimizer.py` owns grid, random, genetic, and Bayesian Python API
  searches and calls `photontest.engine.run.run_backtest` for each trial.
- `photontest/research/walk_forward.py` owns true re-optimizing WFO. WFO writes its
  exact window plan and terminal window receipts through the shared optimization journal.
  Explicit resume reconstructs only a complete contiguous prefix and reruns the first
  missing window from its IS optimization start.
- `photontest-opt` is the file-artifact CLI for deterministic grid/random sweeps. It
  writes parquet, a `photontest.research-provenance.v1` record, and the same SQLite
  optimization-journal schema used through PhotonDesk's managed connection.

The C-slice behavior is now concrete:

1. The parent freezes the exact ordered grid/seeded-random plan before execution. Every terminal
   `ok`, `empty`, or `error` cell is atomically immutable by original ordinal. A process crash loses
   only an uncommitted in-flight cell; resume evaluates only missing cells and never selectively
   retries terminal errors.
2. Resume identity binds schema and engine/research contracts, clean implementation commit/tree or
   immutable build digest, base strategy, data and sample, ordered parameter space, seed/limits,
   objective/direction, capital, options/costs, and capture mode. Any mismatch refuses reuse; there
   is no environment or error-cell override.
3. Native and PhotonDesk contexts use one `OptimizationJournal` implementation. Native supplies a
   local path; PhotonDesk supplies its managed SQLite connection and lock. Orphaned `running` jobs
   become `interrupted`; explicit resume is offered only for `interrupted` or `failed` grid/random
   jobs. Repeated finalization is protected by `(optimization_id, optimization_trial_id)` uniqueness.
4. The CLI records an honest-N shared registry entry using the same key surface as the
   Python registry: `strategy_hash|param_space_hash|objective|data_fingerprint`. The
   manifest stamps the shared registry key and its measured `n`; it does not infer a
   trial count from a partial parquet file.
5. WFO resume uses WFO-specific run/window tables in the same journal implementation. It
   supports deterministic grid/random, anchored/rolling, equal/bar-count windows, and
   `raise`/`skip`; candidate-OOS capture, adaptive/CV search, and mid-window recovery are
   rejected for resume.

CLI parquet artifacts and PhotonDesk run/result rows remain separate output surfaces, while their
resume journal schema and validation code are shared. `TrialRegistry` remains a distinct cross-run
multiple-testing-count store, not a checkpoint implementation.

## Compiled bar core

`photontest/engine/core/` is a Numba kernel that runs whole bars of the V3 loop. It
reads the same compiled program the Python loop builds (`run_simulation`'s setup
locals) and keeps every carried value in flat arrays, so it can stop and resume at
any bar boundary.

- `bridge.run_core` is called right before the bar loop. When the program is inside
  the core's features it runs the bars and writes the outcome back; otherwise
  `program.build_program` raises `Unsupported` and the Python loop runs as before.
- `kernel.py` runs bars; `exprs.py` evaluates SetupSkip/EntrySkip and exit-level
  expressions as bytecode with `expr_eval` semantics; `target_plan.py` is the
  target-position planner on arrays; `numerics.py` holds bit-exact sums;
  `layout.py`/`structs.py` define the arrays; `warmup.py` (`photontest warmup`)
  compiles the kernel once after install.
- The `bar_core` option (`"auto"` default, `"off"`) selects it. Both paths are
  meant to give identical results; `harness.py` and `corpus.py` check the kernel
  bit for bit against the loop on seeded portfolios.
- The kernel's numba cache is dropped whenever a source listed in
  `engine/core/__init__.py::_CORE_SOURCES` changes.

## Numeric precision

Float32 is the contract (decided 2026-11-18, finish plan stage 5).

- Storage: the price cache keeps O, H, L, C, V and numeric input columns as float32 (`SharedDataCache.from_df`
  default). Classification and list codes, the price-round grid and `futures_roll_cost` stay float64. Built-in
  indicators (`compute_indicators`) and `Sum()` of an expression are float32; strategy-clock builds use float64 for
  the families that support it and cast the others.
- Math: arithmetic on two float32 values stays float32, as NumPy does it: `V * C`, `C - ATR(3)`, `C / MA(C, 50)`. A
  number or an offset read keeps float64 (`0.75 * C`, `1 * V * C`, `C[1]`). `compile_static` gets this from NumPy;
  runtime formulas (entry skip, exit rules, quantity, scores) on the flat-expression path (`compiler.flatten_expr`, the
  core kernel, `exits.eval_flatexpr_scalar`) round compared float32-with-float32 arithmetic the same way, so a static
  and a flat runtime form of one test decide a tie alike. AST-family runtime formulas (PositionSum, OrderSum, SetupSum,
  trade aliases, source statistics, calendar reads) compute in float64 with no float32 rounding (`eval_scalar`,
  `core/exprs`) in all three cores, so an exact tie such as `V*C > MA(V*C,5)` can decide differently inside one. Money values (prices filled, fees, quantities, equity) are float64.
- Stop and limit ties: a stop or limit level that rounds to the same float32 value as the bar's float32 price counts
  as that price (`driver_fill_math` trigger-equivalence proof, kernel `_equiv`). The Rust core follows all three
  rules (`round32` nodes in `rust/lower.py`, float32 rounding in `funcs.rs` and `window.rs`).
- Native RealTest is float64 math on prices rounded to 7 significant digits at import (on a control
  case, PhotonTest's float64 indicator values match native within 5e-11). Ordinary results agree to rounding; exact-tie cases can differ
  from native: a flat price against its moving average, a limit touched at the same float32 value.

Measured alternative (branch `exp/float64`, not merged; Python core, 2026-11-18):

| Variant | Engine corpus (326 seeded cases) | Intraday crypto sample | Large daily stock sample (3,241 symbols x 4,994 days) | Cost (quiet machine) |
| --- | --- | --- | --- | --- |
| Float32 (contract) | reference | 1,716 trades, final equity 93,508.82 | 8,687 trades | large sample 13.0 s, 10.9 GB; crypto sample 8.1 s, 0.80 GB |
| Full float64 (cache, indicators, math) | 88 identical, 238 rounding-only (prices <= 6e-8 relative, final equity <= 1.9e-7), 0 trade changes | 4,596 trades, 81,261.96: all from short-hold strategies on a stale flat-price symbol (float64 `MA6` of 0.035157 is 0.035156999999999994, so `C > MA6` exits after 1 bar, not 3) | 8,686 trades: one limit-touch tie dropped, final equity -0.047% | large sample 13.6 s, 11.3 GB; crypto sample 8.4 s, 0.80 GB |
| Float64 math, float32 storage | all identical | byte-identical | identical | large sample 13.9 s, 10.9 GB |

The last variant is not a coherent option: it mixes precisions (`V * C` in float64 against `MA(V * C, 5)` stored as
float32), so exact ties break (4 first-bar ties become 3 in `tests/test_runtime_static_float32_parity.py`). Adopting
full float64 later would also need Rust core changes, moved digests and goldens, and repinned live books.

## Rust core

`rust_core/` builds the `photon_rust_core` extension, a second implementation of the V3
backtest written in Rust. It follows the Python engine's rules
(semantics spec); the Python engine stays the reference.

- The `core` engine option (`"rust"`, `"python"` or `"rust_only"`, which refuses a Python fallback) selects it. Backtests
  default to `"rust"`: the research entry points (managed and PhotonDesk runs, RTS Test and
  Optimize, script sweeps, the research optimizers, the CLI) and, since 2026-11-25, the engine's
  own `run_backtest` and `pt.run_backtest` without `core`. Live trading steps on Rust by default
  (`portfolio_options.core: python` keeps a deployment on Python, since 2026-12-20). `-orders` tries
  Rust first. Scan, step sessions and runs with live step inputs use Python without `core`.
- `photontest/engine/rust/dispatch.py` chooses the core for each backtest. When the Rust
  core cannot run the whole backtest exactly (it raises `RustUnsupported`, the run uses
  Python strategy hooks, or the extension is not installed), the whole run goes to Python.
- Each result records `core_path` (`"rust"` or `"python"`) and, after a fallback,
  `core_fallback = {"requested": "rust", "reason": "..."}`.
- `photontest/engine/rust/` holds the Python side: `normalize.py` builds the normalized
  inputs, `lower.py` lowers strategies to the core's IR, `spec.py` builds the portfolio spec
  and assembles results, `compare.py` checks Rust results against Python.

Option details: [`ENGINE_OPTIONS_QUICK_REF.md`](ENGINE_OPTIONS_QUICK_REF.md#backtest-core-core).

**Event holdings (internal, for whole scripts as parts of a weights book).** The private run option
`_event_holdings` makes a Rust run a model run that returns, per row and symbol, the holdings after the row's close
and the holdings after the next open, plus the account equity (no trades or curves). The next open is a dry run:
after the close the core saves the book (open positions, cash, working orders, run counters), runs the next row's
open phase with every symbol's bar read as the Orders synthetic bar (O = H = L = C = the decision close; static
values and formulas read on it take the decision bar's), records the holdings and puts the book back, then runs the
row for real. A symbol whose data ends, or misses the next row, still gets its synthetic bar, and no balance interest
accrues for the night after the decision close, so the record never depends on the next row. `_event_next_timestamp` adds the session after the last row so the last row gets its open.
It runs on the Rust core only (no Python fallback) and skips the column reuse store. It refuses target mode,
intraday bars, P&L attribution, futures margin, Orders runs and live step inputs, and orders decided or sized on
their own fill bar (`use_prev_bar_for_entries=False` entries, `entry_quantity_expr_timing='fill_bar'`). Pyramid
adds, rebalance trims and exit drains fill at the close, so they are not part of the next-open holdings.

PhotonDesk `SweepService` is a compatibility adapter, not an alternate engine: it keeps
its frontend event and SQLite contract while new optimization routes through the
canonical research and OptimizationService layers.

## Dispatch flow

```text
pt.run_backtest(strategies, data, options=...)
    |
    +--> engine omitted or Photon alias --> photontest.engine.run.run_backtest (V3)
    +--> engine v1 or legacy -----------> migration error (removed)
```

## Strategy types

DSL strategies use `AdvancedStrategy` expressions and are the normal V3 path. Python
strategies implement `StrategyProtocol` or `PythonStrategy` and enter through the
protocol adapter; an all-DSL portfolio still uses the V3 engine.

## File map

```text
photontest/
|-- engine/
|   |-- run.py                    orchestration and portfolio assembly
|   |-- analysis.py               expression analysis and hoisting
|   |-- compiler.py               expression to matrix/AST compilation
|   |-- driver.py                 main V3 bar loop
|   |-- allocator.py              entry allocation and capacity book helpers
|   |-- exits.py                  compiled exit evaluation
|   |-- indicators.py             indicator computation
|   |-- library.py                expression library resolution
|   |-- mtf.py                    multi-timeframe support
|   |-- options.py                option validation and normalization
|   |-- types.py                  compiled strategy and runtime types
|   |-- rt_funcs.py               RealTest function implementations
|   |-- driver_fill_math.py       fill-price math and order qualification
|   |-- driver_accounting.py      position, cash, and PnL accounting
|   |-- driver_runtime.py         runtime state snapshots
|   |-- driver_selectors.py       entry/exit candidate selection
|   |-- driver_entry_semantics.py entry order semantics
|   |-- driver_trace.py           allocator and driver diagnostics
|   |-- results.py                result and trade-row assembly
|   |-- source_clock.py           strategy clocks and named-session windows
|   |-- strategy_clock.py         per-strategy bar-size normalization
|   |-- target_execution.py       target-position execution
|   |-- indicator_registry.py     indicator name to request mapping
|   |-- numba_cache.py            numba cache staleness stamps
|   |-- python_portfolio.py       Python strategies on the engine (`run_backtest_protocol`)
|   `-- core/                     compiled bar core (see above)
|-- engine_advanced_fast.py       `pt.run_backtest`, which routes to V3
|-- indicators_v2.py              retained shared indicator library only
|-- advanced_strategy.py           DSL strategy object
|-- python_strategy.py             Python strategy base class
|-- strategy_protocol.py           strategy protocol interface
|-- dsl_strategy_adapter.py        wraps a DSL strategy for the protocol entry point (runs on V3)
|-- expr_parser.py                 expression grammar to AST
|-- expr_ast.py                    AST node types
|-- expr_eval.py                   AST evaluator (row and scalar)
`-- realtest_normalize.py          RealTest syntax normalization
```

The removed V1 body is intentionally absent from this map. The exact current authority
for options is `docs/reference/ENGINE_OPTIONS_QUICK_REF.md`.


## Supported Python execution paths

V3 is the one engine for declarative DSL strategies and Python strategies.
`run_backtest_protocol` (`engine/python_portfolio.py`) compiles one placeholder strategy per
Python strategy: target mode calls `compile_targets` at each decision boundary; order mode
feeds the `compile_*` matrices in as reserved columns and the driver asks the strategy's hooks
(`on_exit`/`evaluate_exit`, exit stop and limit, quantity, slippage, `on_entry`) for the
position-dependent decisions, with the book, equity and cash at the decision close. Fills,
sizing, costs, cash and results are the engine's. Python hooks run on the Python loop only (the
compiled core and the Rust glue refuse them). The second Python order engine
(`engine_protocol.py`) was removed on 2026-11-18; the retired close-fill reference runner is not
part of the public API.
