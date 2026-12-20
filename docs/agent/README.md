# PhotonTest agent docs

Start here if you’re using PhotonTest with an AI agent through MCP or Python.

**Safety first:** in a source checkout, the agent reads the root [`AGENTS.md`](../../AGENTS.md)
first. Run `photontest doctor` and `photontest reference check` before research and after every
install or upgrade. Set `core: rust_only` on research backtests.

## First run

`photontest quickstart --json` downloads free daily ETF prices (no key), runs the Classic ETF Portfolio sample book on
the Rust core, writes an HTML report and prints the summary as JSON (status, data dates, the book against SPY and an
equal-weight mix, file paths). Through MCP, call `run_quickstart` (`run_demo` is its older name): it does the same
inside the first data root and returns the script path and a `run_id`, so `read_script`, `write_script`,
`run_rts_script`, `get_rts_run` and `compare_runs` continue from there. `offline: true` uses made-up prices and says
so. Report the numbers as past results, not a recommendation, and say that the book runs at Leverage 1.5 and borrows when its
parts add up to more than the account. JSON fields: `status`, `made_up`, `data` (source, path, first, last, sha256), `period`, `book`, `spy` and
`equal_weight` (annual_return, sharpe, max_drawdown, final_value), `windows`, `years`, `year_summary`, `sensitivity`,
`leverage` (gross_mean, gross_max, days_borrowing, interest_per_year), `months_held`, `rules`, `how_picked`,
`caveats`, `next_steps`, `files`; `units` says how to read them (returns are fractions: 0.11 is 11%).

## Track 1: RTS scripts through MCP (start here)

An external agent (Claude Code, Codex, Cursor) writes a RealTest-style `.rts` script and runs it
through the MCP server. Follow the [MCP install steps](AGENTS.md#install-and-start) to add the
server, then configure the agent to start it with:

```bash
photontest-mcp --profile rts --data-root /abs/path/project
```

Write and check the script with `write_script` and `check_script`. Run with `run_rts_script` and
read metrics, trades or equity with `get_rts_run`. After a change, use `compare_runs` to compare
the results. Use `list_numbers` and `sweep_script` to try variants. Pass
`engine_options: {"core": "rust_only"}` to
`run_rts_script` and `sweep_script`, and check that `core_path` is `rust` on each result.

- **Client agent guide**: [`AGENTS.md`](AGENTS.md): install, registration (`.mcp.json`, Codex
  `config.toml`), data roots, the loop, Desk vs no Desk, refusals, payload habits, limits.
  [`mcp.json.example`](mcp.json.example) is a ready `.mcp.json`.
- **RTS tools in detail**: [`../guides/MCP_RTS_WORKFLOW.md`](../guides/MCP_RTS_WORKFLOW.md)
- **RTS language guide**: [`../RTS_LANGUAGE.md`](../RTS_LANGUAGE.md) (also the `language_guide` tool)

## Track 2: PortfolioConfig/DSL

The agent writes `PortfolioConfig` JSON with Photon DSL expressions, either as a reproducible
Python script or through the full MCP tool set (`photontest-mcp`, default `--profile full`).

- **Native/Python (preferred when you want a runnable code artifact)**: generate a reproducible `.py`/notebook that imports PhotonTest and runs end-to-end. This is easiest to version, review, and rerun.
- **MCP (preferred for interactive agent iteration)**: run `photontest-mcp` and let the agent iterate via tools (`validate_portfolio`, `probe_signals`, `start_run`, …) with explicit permission tiers.

If unclear, the agent should ask once: “Do you want a runnable Python file, or do you want me to run this via MCP tools and summarize?”

## Docs

- [Quick start and the first-run demo](../guides/QUICK_START.md)
- **DSL expression language**: [`../reference/DSL_REFERENCE.md`](../reference/DSL_REFERENCE.md) — all indicators, operators, exit-context vars (`high_since_entry`, `close_high_since_entry`, `unrealized_pnl`, ...), MTF, calendar, session variables
- **Cookbook (recipes + API)**: [`COOKBOOK.md`](COOKBOOK.md) — step-by-step for both native Python and MCP workflows
- **RealTest migration guide**: [`../guides/migration/DSL_REALTEST_TO_PHOTON_TRANSLATION_GUIDE.md`](../guides/migration/DSL_REALTEST_TO_PHOTON_TRANSLATION_GUIDE.md)
- **Library/data-block cookbook**: [`../guides/dsl/DSL_LIBRARY_DATABLOCK_COOKBOOK.md`](../guides/dsl/DSL_LIBRARY_DATABLOCK_COOKBOOK.md)
- **Migration examples index**: [`../guides/migration/DSL_REALTEST_MIGRATION_EXAMPLES.md`](../guides/migration/DSL_REALTEST_MIGRATION_EXAMPLES.md)
- [DSL strategy examples](../../examples/dsl_strategies/README.md)
- **Canonical trailing-stop example**: [`../../examples/strategy_library/trend/breakout_trailing_stop.py`](../../examples/strategy_library/trend/breakout_trailing_stop.py) — breakout + `close_high_since_entry - 2 * ATR(14)`
- [Data options and examples](COOKBOOK.md#data-sources)
- [Engine options, including the `core` setting](../reference/ENGINE_OPTIONS_QUICK_REF.md)
- [Engine architecture](../reference/ENGINE_ARCHITECTURE.md)
- **Metrics reference**: [`../reference/METRICS_README.md`](../reference/METRICS_README.md)
- **Strategy library (Python API examples)**: [`../../examples/strategy_library/README.md`](../../examples/strategy_library/README.md)

## Core PortfolioConfig/DSL MCP tools (`--profile full`)

| Tool | Purpose |
|------|---------|
| `audit_realtest_script` | Classify a RealTest `.rts` script before migration/execution |
| `validate_portfolio` | Validate PortfolioConfig JSON before running |
| `probe_signals` | Check signal counts without a full backtest |
| `start_run` | Launch async backtest (returns run_id) |
| `wait_for_run` | Poll until run completes |
| `get_run_result_summary` | Compact result overview |
| `get_run_metrics` | Full metrics dict |
| `get_run_trades` | Paginated trade list |
| `get_run_equity_series` | Equity curve |
| `get_run_drawdown_series` | Drawdown series |

Use async runs (`start_run` + `wait_for_run`) for long jobs. Use small result
tools to keep each response short. Pass `engine_options: {"core": "rust_only"}` to
`start_run`. For small runs, `get_run_result` returns the full result with `core_path`.

## Photon DSL notes for agents

- Check the [DSL reference](../reference/DSL_REFERENCE.md) and [list of supported fields](../reference/dsl/DSL_FIELD_CONTEXT_MATRIX.md) before using an expression.
- Prefer the canonical trailing-watermark vars (`high_since_entry`, `low_since_entry`, `close_high_since_entry`, `close_low_since_entry`) over older rolling-workaround patterns.
- `unrealized_pnl` and `unrealized_pct` are exit-only runtime identifiers.
- The public ergonomic helpers now include `clamp(...)`, `nz(...)`, `x ** y`, and `x // y` in addition to `pow(x, y)`.
- Supported uses of `Extern()` depend on the expression field. See the [Extern reference](../reference/DSL_REFERENCE.md#extern) before using it.
