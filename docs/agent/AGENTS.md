# PhotonTest agent guide

This guide is for an AI agent (Claude Code, Codex, Cursor or similar) that uses PhotonTest through
its MCP server. Copy it into your own project as `AGENTS.md`, or point your agent at it.

PhotonTest is a backtesting engine. Its MCP server lets an agent write, check and run
RealTest-style `.rts` scripts on local data and read the results.

## Safety first

In a PhotonTest source checkout, read the root [`AGENTS.md`](../../AGENTS.md) first and follow it.
In short:

- Before research and after every install or upgrade, run `photontest doctor` and fix every FAIL
  it prints. Then run `photontest reference check` and verify that every case passes.
- Run research on the Rust core only: pass `engine_options: {"core": "rust_only"}` and check that
  `core_path` is `rust` on every result. If a run stops because the Rust core cannot run it, report
  the reason; do not switch cores on your own.
- Use the doctor and reference checks to verify the install.
- Run one backtest at a time, and cap `RAYON_NUM_THREADS`, `NUMBA_NUM_THREADS` and optimizer
  workers at what `photontest doctor` recommends.

## Install and start

Follow the [source install](../../README.md) to set up Python 3.12 and the Rust core. From the
checkout root, with the virtual environment active, add the MCP extra:

```bash
python -m pip install -e ".[data,research,mcp]"
photontest doctor
photontest reference check
```

If you are installing from the beta release folder, add `mcp` to the extras on the local
PhotonTest wheel in the [beta install guide](../guides/BETA_INSTALL.md).

Your agent starts the server and talks to it over standard input and output.

| Flag | What it does |
| --- | --- |
| `--data-root PATH` | A folder the agent may use. Repeat it for more folders. Without it the roots are `./data` and `~/data`. |
| `--profile rts` | Shows only the 19 tools for script work. Use this for `.rts` work. |
| `--profile full` | The default. Adds tools for PortfolioConfig runs, data and optimization. |
| `--permissions` | Use `read_only` to inspect scripts and results or `write_safe` (default) to write scripts. |

## Register the server with your agent

Adding PhotonTest to your agent's config is your choice. Nothing in PhotonTest changes your agent
config for you. Use absolute paths.

Claude Code and Cursor read a project `.mcp.json` (Cursor: `.cursor/mcp.json`). A copy is in
[`mcp.json.example`](mcp.json.example):

```json
{
  "mcpServers": {
    "photontest": {
      "command": "photontest-mcp",
      "args": ["--profile", "rts", "--data-root", "/abs/path/project"]
    }
  }
}
```

Codex reads `~/.codex/config.toml`:

```toml
[mcp_servers.photontest]
command = "photontest-mcp"
args = ["--profile", "rts", "--data-root", "/abs/path/project"]
```

If `photontest-mcp` is not on the agent's `PATH`, use the full path to it, for example
`/abs/path/project/.venv/bin/photontest-mcp`.

On connect, the server sends short instructions with the loop below, so the agent gets the
essentials without reading this file.

## Data roots

Paths supplied to the RTS tools for scripts, data files, output folders and file bindings must be
inside a data root. A path or symlink that leads outside is refused. A script can name inputs of
its own, such as `Import CSVFile`, `DataValueFile` or `Include`. Review the contents before running
a script from someone else.

## The RTS loop

0. **First run.** `run_quickstart` downloads free daily ETF prices (no key) into `photontest_quickstart/` in the
   first data root, runs the Classic ETF Portfolio sample book on the Rust core, writes an HTML report and returns its numbers,
   the `script` path and a `run_id`. Read that script, change it and continue with the steps below. Its numbers are
   past results, not a recommendation.

1. **Find data.** `list_datasets` lists data files in the roots. It is paged: `limit` (default
   100) and `offset`; `truncated: true` means there are more. `describe_dataset` gives the symbols
   and date range of one file; `sampled: true` means it could not scan the whole file, so the range
   may be incomplete. `default_data` shows the data a script without its own data source runs on.
2. **Write.** `write_script(path, source_text)`. New files get normal file permissions.
   `read_script` and `list_scripts` read what is there.
3. **Check.** `check_script(path)` checks the script without running it. It returns
   `{ok, file, counts, diagnostics: [{severity, line, col, end_line, end_col, code, message}]}`. Info rows are
   hidden; pass `include_info: true` to see them. Fix every error before you run.
4. **Run.** `run_rts_script(path, mode: "test", data: "<csv or parquet path inside a root>")`.
   `data` can also be an object such as `{"kind": "csv", "path": "...", "timeframe": "1h"}`.
   `engine_options: {"core": "rust_only"}` runs on the Rust core and stops instead of falling back
   (see below); use it for research. `mode` is `test`
   (default), `scan` or `optimize`; Orders mode is not offered over MCP.
5. **Read results.** `get_rts_run(run_id, part)` with `part` = `status`, `metrics`, `strategies`, `trades` or
   `equity`. `strategies` gives the metrics of each strategy (target trackers included). `wait_s` waits for a run
   that is still going (up to 600). Trades are paged with `offset` and `limit` (default 50). Equity is downsampled
   to `max_points` per curve (default 500).
6. **Change and compare.** Edit the script, check, run again, then
   `compare_runs(run_id_a, run_id_b)`.

`language_guide` returns the RTS language guide, or one section of it with `section`, for example
`Settings`.

`list_columns` lists the trusted column functions a script can name in `Column(...)`: their outputs, parameters with
defaults, warm-ups, extra inputs, full-history outputs and, for a weights tree (`docs/guides/WEIGHT_BOOKS.md`), its
nodes and slots. A tree's parameters are named `<node>__<param>`; pass them in `Column(...)` like any parameter.

### Python columns written by the agent (`--python-dir`, off by default)

The person who starts the server can let the agent write its own Python column and tree modules:

```bash
photontest-mcp --profile rts --data-root /abs/path/project --python-dir /abs/path/project/agent_py
```

- The folder is made if it is missing. Modules live in its package `agent_columns`
  (`/abs/path/project/agent_py/agent_columns/<name>.py`) and a script names them as
  `Column("agent_columns.<name>:<function>", ...)`.
- `write_column_module(name, source)` writes one module (`name` is one identifier, for example `my_book`), loads it
  and returns its column functions in the same shape as `list_columns`; a module that does not load is listed with
  its error. `delete_column_module(name)` deletes it. Both need `write_safe` or `destructive` and exist only with
  `--python-dir`. `list_columns` marks agent modules `"agent": true`.
- A rewrite takes effect at once: after every write or delete the next run loads each agent module from its file
  again, a module that another one imports (`from agent_columns.helpers import ...`) included. The look-ahead checks
  run on agent modules as on any column. A remembered pass of an agent column covers every module file in the
  folder, so any change to any of them, by hand too, makes the next run check again. Runs that use agent modules go
  one at a time.
- Each `run_rts_script` test (and each stored `sweep_script` or `alone_runs` variant) that uses agent modules keeps
  a saved copy of the exact bytes of every agent module it ran, in the run's folder (`agent_columns/<name>.py`),
  and lists each module's sha256 under `agent_modules` (also in `get_rts_run`), so a later rewrite or delete cannot
  lose the code behind a result.
- What is trusted: only plain files directly in that `agent_columns` folder, only in this server process. A link,
  a file anywhere else, a script, a config or a tool call never makes code trusted. The package loads straight from
  the folder; the folder never goes on the import path. Without the option a script
  that names `agent_columns.<name>` is refused with a message that names `--python-dir`.
- Runs that name an agent module stay in this process, even when PhotonDesk runs (`desk_running: true` and a
  `message` that says so, kept for `get_rts_run`); Desk keeps its own trust settings. The check reads the script
  with its Includes and without comments. A `sweep_script` or `alone_runs` call with a Desk
  `session_id` is refused for such a script. `workers` above 1 start separate processes, which do not trust the
  folder: keep `workers: 1`.
- **This is not a sandbox.** An agent module is ordinary Python that runs with the rights of the user who started
  the server: it can read and write files and reach the network. Turn the option on only for an agent you would let
  run code on this computer.

### Number variants

- `list_numbers(path)` lists every number in the script with a stable name, for example
  `fast@9:11` or `data.slowavg@10:20` (the item in lower case, then the line and column of the number). Copy names from this list.
- `sweep_script(path, numbers: [...], mode: "list" | "pct" | "random", values: {name: [...]},
  workers: 1, engine_options: {"core": "rust_only"})` runs
  one variant per set of numbers. It returns one short row per variant (`variant_id`, `numbers`,
  `status`, `metrics`, `run_id`), paged with `offset` and `limit` (default 50), the `best` variant
  (highest Sharpe by default, `best_by` changes the metric; a tie keeps the earliest), plus number curves
  and a grid that refer to variants by `variant_id`. Read a variant's trades or equity through its
  `run_id`. Treat `best` as a diagnostic, not a pick: prefer a broad parameter plateau over a narrow peak.
- `alone_runs(path)` runs each strategy and StatsGroup on its own, with its caps, and compares it
  with the full book. With one strategy it succeeds and says so in a note.

### Worked example

Write `/abs/path/project/scripts/trend.rts`:

```rts
Parameters:
    Fast: 24
    Slow: 96

Settings:
    AccountSize: 100000
    StartDate: Earliest
    EndDate: Latest
    BarSize: Hourly

Data:
    FastAvg: MA(C, Fast)
    SlowAvg: MA(C, Slow)

Strategy: Trend
    Side: Long
    EntrySetup: Cross(FastAvg, SlowAvg)
    ExitRule: FastAvg < SlowAvg
    QtyType: Percent
    Quantity: 20
    MaxPositions: 5
```

Then call, in order:

```text
list_datasets {}                                   -> pick /abs/path/project/data/bars.parquet
write_script  {"path": ".../scripts/trend.rts", "source_text": "..."}
check_script  {"path": ".../scripts/trend.rts"}    -> {"ok": true, ...}
run_rts_script {"path": ".../scripts/trend.rts", "mode": "test",
                "data": "/abs/path/project/data/bars.parquet", "engine_options": {"core": "rust_only"}}
              -> {"run_id": "...", "status": "completed", "metrics": {"NetProfit": ..., "CAGR": ...,
                  "MaxDD": ..., "Sharpe": ..., "MAR": ..., "Trades": ...}, "testlist": {...},
                  "core_path": "rust", "core_fallback": null}
get_rts_run   {"run_id": "...", "part": "trades", "limit": 50}
```

Change `Slow` to 144, check, run again, and call `compare_runs` with both run ids. To try many
values at once, call `list_numbers` and then `sweep_script` with the `Slow` name it gives.

## With or without PhotonDesk

See the [PhotonDesk guide](../../photondesk/README.md) to install and start the desktop app.

- **Desk is not running.** The run happens inside the MCP server. `run_rts_script` waits for it
  and returns `{run_id, status, metrics, testlist, n_trades, data_used, core_path, core_fallback,
  warnings}`, with `metric_units` and a `testlist_note`. `metrics` holds NetProfit, CAGR, MaxDD, Sharpe, MAR and Trades in the same units as sweep rows, `get_rts_run` and `compare_runs` (`get_metric_definitions` gives units; MaxDD is a positive percent). `testlist` is the RealTest results row as RealTest prints it (ROR and MaxDD as fractions).
  `data_used` says which data the run read. The run is saved in the local result store, so
  `get_rts_run` and `compare_runs` work with its `run_id` (with `--profile full`, so do
  `get_run_metrics`, `get_run_trades` and `get_run_equity_series`).
- **Desk is running** on the same computer. The run goes to Desk and shows in the Desk window.
  `run_rts_script` returns at once with `{run_id, session_id, desk_url, status}`; pass
  `wait: true` to wait and get a summary. Read results with `get_rts_run`.

## The `core` option

PhotonTest has two backtest cores.

- `rust` is the default for tests, sweeps and optimizations.
- `python` is the reference engine. Scans use the Python evaluator.

If the Rust core cannot run a script exactly, the whole run falls back to `python` and the result
says so:

- `core_path`: the core that ran, `rust` or `python`.
- `core_fallback`: `null`, or `{"requested": "rust", "reason": "..."}` with the reason.

Set `engine_options: {"core": "rust_only"}` for research runs. It stops with an error if the Rust
core cannot run the script. Set `engine_options: {"core": "python"}` when the user explicitly
requests the reference engine.

Event-timed targets are the one exception: a target strategy with `target_events` (one target
owner that trades at the next open and at this close, each event with its own formula) runs on the
Rust core only and never falls back. `validate_portfolio` and `start_run` accept it in a
PortfolioConfig strategy (`"position_mode": "target"`, `"target_events": {"next_open": "...",
"this_close": "..."}`, no `quantity_expr` or timing); a run Rust cannot take stops with the reason.
Live trading takes it only through the close route with `portfolio_options.core: rust`; see
`docs/reference/TARGET_POSITION_MODE.md`.

## When a run is refused

A refused run returns `success: false`, an `error` text, and `diagnostics` in the same shape as
`check_script`: `line`, `col`, `code` and `message`. The `diagnostic.remedy` text says what to do next. Read the
line and column, fix that line, run `check_script` again, then run. PhotonTest refuses what it
cannot run faithfully; it does not guess. If a construct is refused, rewrite it with something the
[RTS guide](../RTS_LANGUAGE.md) lists, or leave it out and say so.

## Keep answers small

- Every response is compact JSON. Responses in the RTS loop stay under 50 KB by default.
- Keep the `run_id` and read parts of a run when you need them. Do not ask for everything at once.
- Page trades (`offset`, `limit`) and keep `max_points` low for equity.
- Page `list_datasets` and `sweep_script` results instead of raising the limits.
- Prefer `metrics` and `compare_runs` for decisions; read trades only to explain a result.

## Research discipline (recommended practices)

These are recommended defaults for serious strategy work, not hard engine rules. Follow them by default, adapt or skip them when the user asks for a quick exploratory check, and state clearly what was skipped (for example "exploratory run: full sample, zero costs").

1. **Start with a clear hypothesis.** Prefer stating in plain words why the edge should exist (risk premium, flow, microstructure, behavioral) and what would disprove it before tuning numbers.
2. **Separate development from a sealed holdout.** Set aside a holdout period (for example the newest 20% or last 2 to 4 years) before iterating, and avoid inspecting it during development. Inside development, check across multiple regimes or walk-forward splits (`run_walk_forward`, `run_rolling_oos_test`). Run the sealed holdout once on frozen rules; after looking, avoid re-tuning on it and calling it holdout.
3. **Compare against a simple baseline.** Report a relevant benchmark (such as buy-and-hold, 60/40, or cash/T-bills) over the same dates so market beta or cash yield is not mistaken for edge.
4. **Include realistic costs and stress-test them.** Avoid treating a zero-cost backtest as tradable. Include commissions, spread, slippage, and borrow/funding (`Commission`, `Slippage`, `calibrate_slippage`), and check whether the edge survives 1.5x to 2x costs and realistic execution timing (such as next-bar execution for close-computed signals).
5. **Prefer simplicity and parameter plateaus over sharp peaks.** Avoid picking the single highest-Sharpe cell from `sweep_script` or `run_optimize`. Vary key parameters by +/-20% to +/-50% (`sweep_script`, `compute_sensitivity_surface`, `run_sensitivity_analysis`), prefer values inside a broad flat plateau, and keep rule and parameter counts small.
6. **Check trade count, concentration, and multiple testing.** Watch for results driven by too few trades, a handful of outlier trades/symbols, or one lucky year (`run_trade_contribution_analysis`, `run_regime_analysis`, `run_monte_carlo`). Track how many ideas and variants were tried and check overfitting diagnostics (`compute_overfitting_stats`, `run_overfitting_gate`).
7. **Check causality, liquidity, and data hygiene.** Lag breakout and decision signals so a rule does not read the bar it trades on, check limit-fill realism and execution-timing sensitivity, check liquidity/capacity and short-borrow feasibility, and watch for survivorship bias, splits, dividends, and vendor bar glitches.
8. **Judge sleeves inside the whole portfolio.** Check standalone vs combined impact (`alone_runs`), correlation to benchmarks and existing sleeves, and shared-cash or margin caps.
9. **Paper trade before risking capital.** Treat a passing backtest and holdout as a case for paper trading to check fills, timing, and backtest-to-live drift, not immediate live money.

## Limits of what results mean

The full list is in [`../LIMITATIONS.md`](../LIMITATIONS.md). In short:

- A backtest is research. It does not authorise live trading or sending orders to a broker.
- PhotonTest is not a drop-in RealTest replacement. A matching local result does not prove parity
  with RealTest; parity claims need a run in native RealTest on the same data.
- Some RealTest constructs are refused rather than approximated. The check and the run name them.
- The bundled demo data is synthetic. It is not market history and says nothing about how a
  strategy would have done.
- Your own data must be correct: adjustments, membership, sessions and currency are your
  responsibility.
- Orders mode writes an order file. It never sends an order, and it is not offered over MCP.

## Read more

- [`../RTS_LANGUAGE.md`](../RTS_LANGUAGE.md): the RTS language guide (also through the
  `language_guide` tool).
- [`../guides/MCP_RTS_WORKFLOW.md`](../guides/MCP_RTS_WORKFLOW.md): the RTS tools in detail,
  including how runs reach Desk.
- [`../reference/ENGINE_OPTIONS_QUICK_REF.md`](../reference/ENGINE_OPTIONS_QUICK_REF.md): engine
  options, including `core`.
- [`COOKBOOK.md`](COOKBOOK.md): recipes, including the PortfolioConfig/DSL track.
- [`../LIMITATIONS.md`](../LIMITATIONS.md): what PhotonTest does not do.
