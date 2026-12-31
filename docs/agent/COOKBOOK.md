# PhotonTest agent cookbook

Use these recipes to write, check and backtest PhotonTest strategies with an AI agent.

## Track 1 (start here): RTS scripts through MCP

Use this when an external agent (Claude Code, Codex, Cursor) should write and run a RealTest-style
`.rts` script. The [agent guide](AGENTS.md) covers installation and registration. See the [tool
reference](../guides/MCP_RTS_WORKFLOW.md) and [RTS language guide](../RTS_LANGUAGE.md) for details.

```bash
photontest-mcp --profile rts --data-root /abs/path/project
```

1) **Find data**: `list_datasets(limit=100, offset=0)`, `describe_dataset(...)`, `default_data()`; new data: `data_check(source, calendar="NYSE")`
2) **Write**: `write_script(path, source_text)`
3) **Check**: `check_script(path)`; fix every `error` row (each has `line`, `col`, `code`, `message`)
4) **Run**: `run_rts_script(path, mode="test", data="/abs/path/project/data/bars.parquet", engine_options={"core": "rust_only"})`
   - Without PhotonDesk: returns `run_id`, `metrics` (key metrics in PhotonTest units), `testlist` (the RealTest results row), `n_trades`, `data_used`, `core_path`, `core_fallback`
   - With PhotonDesk running: returns `run_id`, `session_id`, `desk_url`; `wait=true` adds a summary
   - Verify `core_path == "rust"` on the completed result.
5) **Results**: `get_rts_run(run_id, part="metrics")`, `get_rts_run(run_id, part="trades", offset=0, limit=100)`, `get_rts_run(run_id, part="equity", max_points=500)`
6) **Change and compare**: edit, check, run again, `compare_runs(run_id_a, run_id_b)`
7) **Number variants**: `list_numbers(path)`, then `sweep_script(path, numbers=["fast@9:11"], mode="list", values={"fast@9:11": [10, 20, 40]}, workers=1, engine_options={"core": "rust_only"})`. Read each variant's results through its `run_id`.

8) **From Python, Parameters by name and strategy subsets** (no regex edits of the script text):
   ```python
   from photontest.rts_variants import run_script, variant_source
   result = run_script(
       "book.rts", params={"SizeHedge": 30}, drop=["hedge"], data="bars.parquet",
       engine_options={"core": "rust_only"},
   )
   assert result.core_path == "rust"
   text = variant_source("book.rts", params={"SizeHedge": 30}, keep=["trend", "dip"])  # the text it would run
   ```
   `params` replaces each named `Parameters:` value (a range becomes that number); `keep` or `drop` picks Strategy
   blocks and prunes StatsGroup `Using` lists. Other keyword arguments go to `run_rts`.

A refused run returns `success: false` with `diagnostics` in the `check_script` shape.

## Track 2: PortfolioConfig/DSL

### Choose a workflow (both are first-class)

#### Native/Python (preferred when you want a runnable code artifact)

Use this when the deliverable should be a reproducible `.py` (or notebook) you can commit and rerun:
- You can import PhotonTest directly and orchestrate any analysis you want.
- You can still use the exact same `PortfolioConfig` JSON as the artifact-of-record.

#### MCP (preferred for interactive agent-driven iteration)

Use this when you want an external agent (Cursor, Codex and similar) to iterate by calling tools:
- Clear tool schemas + permission tiers.
- Async-friendly (`start_run` + `wait_for_run`) so long runs don’t time out.

If unclear, ask once: **“Do you want a runnable Python file, or do you want me to run this via MCP tools and summarize?”**

## Shared PortfolioConfig invariants (don’t break these)

- **Use `PortfolioConfig` JSON as the artifact-of-record** (store it, re-run from it).
- Always **`validate_portfolio`** before running.
- Always **`probe_signals`** after edits (catch 0-trade configs early).
- Avoid lookahead: breakout levels must be lagged (e.g. `HHV(H, 252)[1]`).
- Prefer **small result tools** (summary/metrics/series/trade pagination) over full payloads unless needed.

## Photon DSL quick guidance

- Use the [migration guide](../guides/migration/DSL_REALTEST_TO_PHOTON_TRANSLATION_GUIDE.md) and
  [data-block recipes](../guides/dsl/DSL_LIBRARY_DATABLOCK_COOKBOOK.md) when moving a RealTest strategy.
- Use the [DSL reference](../reference/DSL_REFERENCE.md) for operators, indicators and which expressions each field accepts.
- Prefer canonical trailing-watermark vars over rolling lookback workarounds.
- In supported live expression fields, `Extern(strategy_name)` marks a strategy
  dependency and can appear in `limit_extra`.
- Use `Extern(@strategy, Shares = 0)` in entry setup, setup skip, quantity, exit rule,
  and entry or exit limit and stop formulas.
- `Extern(SYMBOL, expr)` reads another symbol in supported live fields. The
  `limit_extra` field excludes this form. See the [Extern reference](../reference/DSL_REFERENCE.md#extern).
- The additive ergonomic helpers now include `clamp(...)`, `nz(...)`, `x ** y`, and `x // y`.

Canonical trailing-stop pattern:

```python
PortfolioConfig(
    name="BreakoutTrail",
    data_source="demo_etf",
    strategies=[
        StrategyConfig(
            name="BreakoutTrailingStop",
            side="long",
            entry_setup="C > HHV(H, 20)[1]",
            exit_rule="(C < close_high_since_entry - 2 * ATR(14)) | (bars_held >= 60)",
            setup_score="ROC(20)",
            max_positions=2,
            qty_type="percent",
            quantity=0.25,
        )
    ],
)
```

Exit-only loss-control pattern:

```python
exit_rule="(unrealized_pct <= -0.05) | (bars_held >= 20)"
quantity_expr="clamp(0.20 / nz(ATR(14), 1), 0.05, 0.25)"
```

## Common Mistakes

### entry_price vs fill_price

`entry_price` is not a DSL identifier and will cause a TypingError.

```python
# ❌ WRONG
slippage = "0.001 * entry_price"

# ✅ CORRECT
slippage = "0.001 * fill_price"
```

`fill_price` is only available in: `exit_rule`, `exit_price`, `slippage`.
It is NOT available in `entry_setup` or `entry_limit`.

## Building blocks by use case

- Daily mean reversion: `examples/strategy_library/mean_reversion/` for daily MR building blocks and order variants.
- Monthly stock momentum: `examples/strategy_library/cross_sectional/top_n_momentum_large_cap.py` for a bounded monthly Top-N equity momentum block.
- Weekly ETF rotation: `examples/strategy_library/rotation/weekly_asset_class_rotation.py` for weekly relative-strength selection with an absolute trend filter and cash fallback.
- Multi-sleeve portfolio: `examples/dsl_strategies/advanced/portfolios/sp500_three_sleeve_profile_portfolio.py` and `examples/strategy_library/showcase/core_satellite_vol_target.py` for shared portfolio sleeves and showcase composition.
- RealTest-style scripts: the [import guide](../guides/IMPORT_REALTEST_SCRIPT.md) shows how to
  run a script on a data file you provide.
- Signed target allocation: `examples/strategy_library/allocation/signed_target_rebalance.py` for
  long/short/flat target weights with drift and minimum-value deadbands.

### Target-position workflow

Set `position_mode="target"`, provide `quantity_expr`, and use `qty_type="weight"` for decimal
weights (`0.25` means 25%). Validate and run through the normal portfolio route. The additive run
result contains `target.decisions`, sparse `adjustments`, desired `orders`, attributed `fills`,
`external_fills`, trade episodes, and reconciliation metrics. MCP users use the existing run-result
retrieval method; `get_run_trades` intentionally retains its ordinary compatibility meaning.

## Recipe patterns

Some names that older RealTest-style configs got from the legacy helper layer
are documented library recipes rather than stock DSL primitives. Prefer `library` plus
`engine_options={"use_library_data_block": True}` for them.
The `use_legacy_helpers` and `with_realtest_helpers` options were removed on 2026-11-16:
setting either to True is an error, and the engine no longer injects helper matrices.
Define `CanTrade`, `VolRank` and the other names in the Library, the data or a
feature provider instead.

### BTC regime recipe

Use `Extern()` to apply BTC's trend signals to every symbol in the portfolio.

```python
library = {
    "btc_above_average": "Extern(BTCUSDT, C > MA(C, 100))",
    "btc_below_average": "Extern(BTCUSDT, C < MA(C, 100))",
    "btc_trend_quality": "Extern(BTCUSDT, KER(15) > 0.4)",
}

PortfolioConfig(
    name="BTC Regime Recipe",
    data_source="./daily_crypto_bars.parquet",
    library=library,
    engine_options={"use_library_data_block": True},
    strategies=[
        StrategyConfig(
            name="btc_trend_example",
            side="long",
            entry_setup="btc_above_average & btc_trend_quality & (C > MA(C, 30))",
            exit_rule="btc_below_average | (bars_held >= 12)",
            qty_type="percent",
            quantity=0.08,
            max_positions=3,
        )
    ],
)
```

- Supply your own daily Parquet file with `BTCUSDT` among its symbols.
- `KER(15)` measures how directly BTC moved over 15 bars. The ratio is higher when the move has fewer reversals.

### Eligible symbols and market breadth

Rank the loaded symbols by average daily dollar volume and measure how many of
the top 30 are above their 50-day moving average.

```python
library = {
    "LiquidityRank": "#rank(MA(C * V, 15))",
    "CanTrade": "LiquidityRank <= 30 and PeriodSelected",
    "ReadyForBreadth": "CanTrade and C > 0 and MA(C, 50) > 0",
    "MarketBreadth": "#avg(if(ReadyForBreadth, C > MA(C, 50), nan))",
}
engine_options = {"use_library_data_block": True}
```

- `PeriodSelected` uses `analysis_start` and `analysis_end` as its date window (or `start_date` and `end_date` when passed as engine aliases). A date-only end includes the whole final day for intraday bars. Only `analysis_start` also moves the first trading day; to end a test, cut the data (see [Test dates](../reference/ENGINE_OPTIONS_QUICK_REF.md#test-dates)).
- `MarketBreadth` is a fraction. `#avg` skips rows without a valid price or moving average.
- To keep ranks from a wider universe when loading a subset, compute them across that wider universe and supply the result as a data column.
- `use_library_data_block=True` copies your `CanTrade` into the compatibility alias `CanTrade_like`.

### RealTest-style allocator aliases

`use_library_data_block=True` copies these library keys into the older `*_rt`
alias names that the allocator also accepts:

```python
library.update(
    {
        "quantity_multiplier": "1 + 0*C",
        "max_positions_multiplier": "0.9 + 0*C",
        "basemaxexposure": "1 + 0*C",
        "maxlongnetexposure": "1 + 0*C",
        "maxshortnetexposure": "1 + 0*C",
    }
)
```

- Runtime aliasing maps these to `quantity_multiplier_rt`, `max_positions_multiplier_rt`, `basemaxexposure_rt`, `maxlongnetexposure_rt`, and `maxshortnetexposure_rt`.
- Replace the placeholder formulas above with your portfolio-specific sizing or exposure logic; keep the bundle as a documented recipe set rather than a stock DSL primitive family.

## Engine selection

**Photon (V3) is the default engine.** No special opt-in needed — just omit `engine` from options.

| Value | Engine | Notes |
|-------|--------|-------|
| `"photon"` (or omit) | **Photon V3** | Default, recommended |
| `"v1"` / `"legacy"` | — | Removed 2026-07-30; raises `ValueError` (`"advanced_fast"` is a deprecated alias of the default) |

- **Python strategies**: use `run_backtest_protocol(...)` (separate entrypoint)

### Backtest core (`core`)

Backtests try the Rust core by default. If Rust cannot run the backtest, PhotonTest falls back to
Python with a warning and records the reason in `core_fallback`. For research, pass
`engine_options={"core": "rust_only"}` and verify `core_path == "rust"` on each result.
Use `options={"core": "rust_only"}` when calling the engine directly.
See [`../reference/ENGINE_OPTIONS_QUICK_REF.md`](../reference/ENGINE_OPTIONS_QUICK_REF.md#backtest-core-core).

For the full architecture, see [`../reference/ENGINE_ARCHITECTURE.md`](../reference/ENGINE_ARCHITECTURE.md).

## Data sources

- `data_source="demo_etf"` generates synthetic daily bars offline.
- `data_source="yahoo:SPY,QQQ"` (or `yfinance:`) uses free daily Yahoo Finance prices, saved after the first download. It needs the `data` extra.
- `data_source="/abs/path/project/data/bars.csv"` uses a local file you provide. A Parquet file needs the `data` extra.

Use a saved data file when you need to repeat a backtest on the same input. Examples with
`demo_etf` check the setup and illustrate the tools. Their performance numbers come from made-up prices.

## Track 2a: Native/Python workflow (reproducible script)

### Minimal template (AgentSession orchestration)

```python
from photontest_agent.session import AgentSession, AgentSessionConfig
from photontest.app_services.domain.portfolio_config import PortfolioConfig, StrategyConfig

def run_research():
    session = AgentSession(AgentSessionConfig(permissions="write_safe"))
    pc = PortfolioConfig(
        name="RSI2_Demo",
        description="Buy when RSI(2) < 15. Exit when RSI(2) > 50 or after 10 bars.",
        data_source="demo_etf",
        start_date="2023-01-01",
        end_date="2024-12-31",
        strategies=[
            StrategyConfig(
                name="RSI2",
                side="long",
                entry_setup="RSI(2) < 15",
                exit_rule="(RSI(2) > 50) | (bars_held >= 10)",
                setup_score="-RSI(2)",
                max_positions=1,
                qty_type="percent",
                quantity=1.0,
                indicators=[],
            )
        ],
    )

    v = session.validate_portfolio(pc)
    assert v["valid"], v

    probe = session.probe_signals(pc, data_source=pc.data_source, start_date=pc.start_date, end_date=pc.end_date)
    if probe.get("entry_matches", 0) == 0:
        raise RuntimeError(f"0-trade config (probe): {probe}")

    engine_options = {"core": "rust_only"}
    res = session.run_backtest_and_wait(
        portfolio_name=pc.name,
        data_source=pc.data_source,
        start_date=pc.start_date,
        end_date=pc.end_date,
        portfolio_config=pc,
        engine_options=engine_options,
    )
    if res["status"] != "completed":
        raise RuntimeError(res["error"])
    result = session.get_run_result(res["run_id"])
    assert result.core_path == "rust"
    return res
```

### Optional: native Python automation loop

If you’re running inside the PhotonTest runtime and want an automated generate→validate→probe→run→fix loop, see:
- `photontest_agent/workflow.py`: `StrategyDevelopmentWorkflow` and `develop_strategy(...)`

This is a Python orchestration helper, not a shipped embedded PhotonDesk AI
provider. PhotonDesk beta users should use MCP or `AgentSession`.

## Track 2b: PortfolioConfig through MCP (external agents)

### Start MCP server (stdio, recommended)

```bash
photontest-mcp --permissions write_safe
```

This uses the default `--profile full` for PortfolioConfig research. For RTS script
work only, use `--profile rts` (see Track 1). With PhotonLive Pro an agent only looks at live scripts until the server
is started with `--enable-live-mutations`.

### HTTP client example

`examples/mcp_server_usage.py` connects to `http://localhost:8766`. Start the
HTTP service with `photontest-mcp --http --port 8766` and set
`PHOTONTEST_MCP_TOKEN` in the protected environment of both the server and the
client process to the same value. The example exits nonzero when it cannot
connect, so a successful process exit reflects a reachable service.

### Recommended tool-call sequence

0) **Audit RealTest scripts before migration**
- `audit_realtest_script(script_path="path/to/strategy.rts")`

1) **Validate JSON**
- `validate_portfolio(portfolio_config_json="...")`

2) **Probe signals**
- `probe_signals(portfolio_config_json="...", data_source="demo_etf", start_date="2023-01-01", end_date="2024-12-31")`

3) **Run async**
- `start_run(..., engine_options={"core": "rust_only"})`
- `wait_for_run(run_id)`
- For small runs, use `get_run_result(run_id)` to check `core_path == "rust"`.

4) **Fetch small results**
- `get_run_result_summary(run_id)`
- `get_run_metrics(run_id)`
- `get_run_equity_series(run_id, curve="Combined")`
- `get_run_drawdown_series(run_id, curve="Combined")`
- `get_run_trades(run_id, offset=0, limit=50)`

Prefer async (`start_run`/`wait_for_run`) over `run_backtest` for anything non-trivial (blocking tool calls may time out).

## Multi-Timeframe (MTF) strategies

Use higher-timeframe indicators in intraday strategies. The engine aggregates base bars to the target timeframe (or uses user-provided data), evaluates indicators there, and broadcasts results back with configurable lag.

### Syntax

```python
Daily(expr)          # yesterday's daily value (lag=1, default)
Daily(expr, 0)       # current forming daily bar (running aggregate, updates intrabar)
Daily(expr, 2)       # 2 days ago
Hourly(expr)         # previous completed hourly bar
Hourly(expr, 0)      # current forming hourly bar
Weekly(expr)         # previous completed weekly bar
TF(M15, RSI(14))    # 15-min RSI (generic syntax)
TF(H4, ATR(10))     # 4-hour ATR
```

Target timeframe must be >= base timeframe and an integer multiple.

### Classic patterns

**Daily trend + intraday breakout:**
```python
AdvancedStrategy(
    name="trend_breakout", side="long",
    entry_setup="Daily(C) > Daily(MA(C, 20)) & H > SessionHigh[1] & SessionBarNum > 6",
    exit_rule="EndOfDay == 1",
    exit_stop="fill_price - Daily(ATR(5)) * 1.0",
)
```

**Live RSI on current forming hour (lag=0):**
```python
AdvancedStrategy(
    name="live_rsi", side="long",
    entry_setup="Daily(C > MA(C, 50)) & Hourly(RSI(14), 0) < 25",
    exit_rule="Hourly(RSI(14), 0) > 55 | EndOfDay == 1",
)
```

### External daily data

Supply a daily CSV with the opening and closing prices you want the backtest to use:

```python
from photontest import load_csv

daily_df = load_csv("daily_qqq.csv", symbol="QQQ").set_index("symbol", append=True)
result = run_backtest(strategy, intra_df, options={
    "core": "rust_only",
    "timeframe": "5m",
    "tf_data": {"1d": daily_df},
})
assert result["core_path"] == "rust"
```

Symbol alignment is automatic — external data with different symbol order or subset works correctly. Missing symbols get NaN.

### Lag semantics

| Lag | Meaning | Output shape |
|-----|---------|-------------|
| 1 (default) | Previous *completed* bar | Constant within period |
| 0 | Current *forming* bar (running aggregate) | Updates at each base bar |
| N >= 2 | N completed bars ago | Constant within period |

### Rules

- TF expressions work in all expression fields (`entry_setup`, `exit_rule`, `exit_stop`, etc.)
- Nesting banned: `Daily(Hourly(C))` → error
- Offset on TF banned: `Daily(C)[2]` → use `Daily(C, 2)` instead
- Position-context vars (`fill_price`, `bars_held`) not allowed inside TF expressions
- **`exit_stop`/`exit_limit` limitation**: these expressions only support OHLCV variables, `fill_price`, and pre-computed TF variables (e.g. `Daily(ATR(5))`). Raw indicator calls like `ATR(14)` do **not** resolve in exit order expressions — use `fill_price * 0.95` for percentage stops, or wrap indicators in a TF function.

See the [DSL examples](../../examples/dsl_strategies/README.md) and the [timeframe reference](../reference/dsl/multi_timeframe_dsl.md).

## Variant comparison

- Run A and B (two run_ids) with only one change at a time.
- Compare with `get_run_metrics(run_id)` and (if needed) `get_run_trades` samples.

## Robustness & analysis tools (MCP or native)

These operate on an existing completed run:
- `run_rolling_oos_test(run_id, n_windows=4)` — splits ONE completed run into windows (a quick consistency check, not re-optimization)
- `run_monte_carlo(run_id, method="bootstrap", n_simulations=1000, seed=...)` — `bootstrap` redraws the run's returns: the range of end values and drawdowns. `shuffle` reorders its trades: drawdowns only, because the end value cannot change
- `run_trade_contribution_analysis(run_id=...)` — how much of the run's P&L depends on its best and worst trades
- `run_regime_analysis(run_id, benchmark="SPY")` — results while the benchmark rose, fell or went sideways, each day by the close of the day before. Leave out `benchmark` when the run has a `benchmark_source`
- `analyze_trade_patterns(run_id)` — results by weekday and month of entry, streaks and holding time
- `generate_notebook_snippet(run_id)`

## Optimization and walk-forward testing

Research-grade, in-process (one shared data cache reused across every trial — fast enough for
100s–1000s of evals; distinct from `run_parameter_sweep`, which subprocess-runs and caps at 50):

- `run_optimize(portfolio_name, param_space, objective="Sharpe", method="grid"|"random", direction="max"|"min", n_workers=1, ...)`
  — grid/random search; `param_space` maps **Photon engine-option keys** to candidate lists (grid) or
  `[lo, hi]` (random), e.g. `{"slippage_bps": [0, 10, 50]}`. `objective` is a metrics key
  (`"Sharpe"`, `"TotalReturnPct"`, …) or `"final_equity"`. Returns the best config + top-N trials +
  status counts. (Sweeping *strategy* parameters is a follow-on; today's keys are engine options.)
- `run_walk_forward_optimize(portfolio_name, param_space, n_windows=3, anchored=True, warmup_bars=60, ...)`
  — TRUE walk-forward: optimize on each in-sample window, freeze the winner, score it out-of-sample,
  each on the window's own days, first day included. Indicators read all earlier bars. The winner trades
  `warmup_bars` before the window, so it opens with the positions it would hold. Returns every
  independent window and its descriptive metrics. These windows do not carry holdings, cash, orders, or winner-switching costs. Non-overlapping windows also return a
  hypothetical independent-window index; overlapping windows return no combined curve or
  aggregate candidate-return matrix because that would duplicate economic periods.
- `compute_overfitting_stats(returns=… | returns_matrix=…)` — PSR / deflated Sharpe / PBO (read-only).

Native equivalents live in `photontest.research` (`optimizer.optimize`, `walk_forward.walk_forward_optimize`,
`portfolio_adapter.optimize_portfolio` / `walk_forward_optimize_portfolio`, `metrics.overfitting`).

### Questions about one script's result

```python
import photontest as pt

result = pt.robust("book.rts", workers=2)  # up to about 60 short runs; the command is: photontest robust book.rts --json
for row in result["conclusion"]:           # one line per question: fine, look closer or no answer
    print(row["answer"], row["question"], row["line"])
result["answers"]                          # the numbers behind them: settings, past, best_trades, resamples, day, costs, market, money, timing
```

What each answer does and when it says "look closer":
[Questions about one result](../guides/IMPORT_REALTEST_SCRIPT.md#questions-about-one-result-photontest-extension). `day` is
there only for a script that names EndOfMonth or EndOfWeek, and `timing` is a table without a line. The nearby settings and the other days count as tries of the script.

### What happened after a formula

```python
report = pt.signal("book.rts", item="Score", bars=(1, 5, 20))  # the command: photontest signal book.rts --item Score --json
for answer in report["answers"]:                               # groups or events, path, years, data
    print(answer["title"], answer["numbers"], answer["look_closer"])
```

How it measures, and what its error allows for:
[Signal report](../guides/IMPORT_REALTEST_SCRIPT.md#what-happened-after-a-formula-photontest-extension).

### Walk-forward for an RTS script with positions carried

`walk_forward_script` picks `Parameters` values per window and replays them as ONE ordinary run, so positions,
working orders, cash and S.* state carry across every boundary (RTS `WalkForward:` / `OptWalkForward` syntax stays
refused; this is the Python route):

```python
from photontest.research.rts_walk_forward import walk_forward_script

wf = walk_forward_script("book.rts", {"Len": [10, 20, 40], "Qty": [50, 100]}, first_oos="2021-01-01",
                         oos_months=12, engine_options={"core": "rust_only"}, workers=1)
wf.windows            # IS/OOS dates, chosen values, IS score, gap to runner-up, OOS return/Sharpe/percentile
wf.stats              # stitched vs baseline (authored values): full OOS, 2018+, 2025+
wf.stability, wf.mean_oos_percentile   # 50% means no selection skill
wf.candidate_returns  # dates x candidates, for PBO or deflated Sharpe
```

Each candidate runs once over the full span; the IS score is a 4-year half-life weighted Sharpe (age from the IS
end); windows are anchored by default (`anchored=False, is_years=...` for rolling). Every switched formula becomes
`If(BarDate < boundary, f[p1], f[p2])`, and Data/Library items that depend on a switched parameter are prepared
once per value set over the full history (`switched_source` shows the text). A switched parameter used outside
Data, Library, `Quantity` and strategy formula fields raises. Boundaries are decision dates. The Rust core cannot
yet run a switched price field (`EntryLimit`, `ExitStop`, ...). With `rust_only` it refuses those scripts.
`end="2024-12-31"` stops every run at that date, and the bars after it stay hidden as a sealed holdout hides
them: `EndDate: Latest` and `NumBars` count from the last bar on or before `end`, so the result equals a run on the
file cut at `end` (an `Offsets:` script and a Parent `tf_data` source cannot be cut yet and refuse `end`).

## Point-in-time features (fundamentals, events and corporate actions)

`photontest.data_sources.feature_provider.enrich_ohlcv_df(df, fundamentals=…, events=…, corporate_actions=…)`
joins PIT feature columns onto the (date, symbol) OHLCV frame; `build_enriched_cache(df, …)` does that
then builds the cache in one call. Every feature becomes referenceable by name in strategy expressions
(numeric kept numeric; categorical like `sector` → stable codes), e.g. `entry_setup="has_earnings_today > 0"`
or filtering on a forward-filled `market_cap`. PIT-safe (no look-ahead) and recon-neutral (no tables →
unchanged frame). Corp-action features (`split_ratio`/`dividend`) are queryable, NOT auto-applied as
price adjustments. Callers supply already-fetched, normalized tables (no fetch here).

## Export / reports

- `generate_html_report(run_id)`
- `generate_equity_chart(run_id)` (add the `plot_images` extra to your install)
- `export_metrics_csv(run_id)`

## Direct engine usage vs AgentSession

### Low-level: `run_backtest()` from `photontest.engine.run`

Returns a raw dict — no pre-computed metrics:

```python
from photontest.engine.run import run_backtest

result = run_backtest(
    strategies=strat, df_or_cache=df, initial_capital=100_000,
    options={"core": "rust_only"},
)
assert result["core_path"] == "rust"
# result keys: equity_curve, bar_dates, trades, final_equity, initial_capital,
#              strategy_name, engine, symbols, bar_dates, order_history, ...
equity_curve = result["equity_curve"]  # list[float]
bar_dates    = result["bar_dates"]     # list[str]
trades       = result["trades"]        # list[dict]
```

Compute metrics manually from equity_curve if needed.

### High-level: AgentSession

Computes metrics automatically after the run:

```python
from photontest_agent.session import AgentSession

session = AgentSession()
out = session.run_backtest_and_wait(
    "MyPortfolio", "demo_etf", "2020-01-01", "2024-12-31",
    portfolio_config=pc, engine_options={"core": "rust_only"},
)
if out["status"] != "completed":
    raise RuntimeError(out["error"])
metrics = out["metrics"]                        # pre-computed metrics dict
result  = session.get_run_result(out["run_id"]) # ResultModel with .equity_curves
assert result.core_path == "rust"
```

## Debugging worker crashes

When a backtest fails with "Backtest failed: Worker exited with code 1", the full traceback is in the worker artifact log:

```
~/.local/share/photontest_gui/artifacts/<run_id>/worker_events.jsonl  (legacy dir name kept for persisted data)
```

Look for lines with `"type": "error"` — the `"traceback"` field contains the full Python traceback.

The traceback is also in the `error` field of the dict that `run_backtest_and_wait()` returns.


## Native daily comparison, without services

Run `python examples/native_daily_compare.py` from the repository root in the
installed PhotonTest environment. It loads one synthetic OHLCV panel, constructs
one `SharedDataCache`, compares two holding periods with the same costs, and prints
metrics and trades. Add `--plot` for the equity chart, or run the `# %%` cells
interactively. The demo uses no provider, broker, database or AgentSession.
Replace its panel with your supported data loader for real research; the synthetic
performance has no investment meaning. Native Percent quantity `0.2` means 20%.

For PhotonDesk use Run → inspect execution assumptions/trades → Compare; export
only after edits save successfully. For Agent/MCP use validate → probe → run →
wait → small metrics/trades results. These are alternative entry points, not
requirements to combine every layer in an ordinary Python backtest.
