# RTS scripts through MCP and PhotonDesk

External agents can edit, check and run `.rts` scripts. The embedded Desk copilot
remains read-only. The client-facing guide, with install and registration, is
[`docs/agent/AGENTS.md`](../agent/AGENTS.md).

Start the server with only the script tools:

```bash
photontest-mcp --profile rts --data-root /path/to/project
```

`--profile rts` shows the 23 tools below (`share_upload` only with `--enable-sharing`). `--profile full` (the default) shows all 77
tools, including PortfolioConfig/DSL runs, data sync and optimisation.
With PhotonLive Pro both profiles also have its [live tools](../agent/AGENTS.md#trade-with-photonlive-pro).
On connect the server sends MCP `instructions` that describe the loop: write, check,
run, read results, change, compare.

| Tool | Input | Result |
| --- | --- | --- |
| `run_quickstart` | optional `offline`, `refresh` | first run: downloads free ETF prices into `photontest_quickstart/` in the first root, runs the Classic ETF Portfolio book, writes a report; returns its numbers, `report`, `script` and a `run_id` |
| `list_scripts` | none | `.rts` paths under the agent's configured data roots |
| `read_script` | `path` | `path`, `source_text` (UTF-8 or Windows cp1252) |
| `write_script` | `path`, `source_text` | saved path and byte count |
| `check_script` | `path`, optional `source_text`, `mode`, `data`, `include_info` | `{ok, file, counts, diagnostics:[{severity, line, col, end_line, end_col, code, message}]}`; info rows only with `include_info: true` |
| `language_guide` | optional `section` heading, e.g. `Settings` | the whole [RTS guide](../RTS_LANGUAGE.md) or that section |
| `default_data` | none | resolved default-data specification, or `"none"` |
| `list_columns` | none | the Python column functions a script can read, with their arguments |
| `list_datasets` | optional `limit` (default 100), `offset` | data files in the roots, with `truncated` when more remain |
| `describe_dataset` | dataset path | symbols and date range; `sampled: true` when the whole file was not scanned |
| `data_check` | `source` (a script, a data file or `yahoo:SPY,QQQ`), optional `calendar`, `data`, `bindings` | what looks wrong in the prices, in words; at most 20 symbols of each kind. See [Check the prices first](../data/DATA_SOURCES.md#check-the-prices-first) |
| `run_rts_script` | `path` or `source_text`, optional `mode`, `data`, `engine_options`, `bindings`, `output_dir`, `wait`, `wait_s` | in-process: run handle and metrics; with Desk: Desk run ID and URL |
| `get_rts_run` | `run_id`, optional `part`, `wait_s`, `offset`, `limit`, `max_points` | status and the requested `metrics`, `trades` or `equity` |
| `get_metric_definitions` | optional `names` | each metric's unit, direction and meaning |
| `compare_runs` | `run_id_a`, `run_id_b`, optional `metrics` | metric deltas |
| `list_numbers` | `path` | every number in the script with a stable name such as `fast@9:11` |
| `sweep_script` | `path`, `numbers`, `mode` (`list`, `pct`, `random`), `values`, `offset`, `limit` | one row per variant (`variant_id, numbers, status, metrics, run_id`), plus curves and grid by variant id |
| `signal_report` | `path` or `run_id` | what prices did after the script's formula or condition, with an error that allows for overlap |
| `robustness_report` | `path` or `run_id` | questions about one result, one line each: nearby settings, numbers chosen by the past, costs, best trades, timing, market, size; `wait=false` returns at once with Desk, then ask with `run_id` |
| `alone_runs` | `path` | each strategy and StatsGroup run alone; one strategy succeeds with a note |
| `share_preview` | one of `run_id`, `results_dir`, `script_path`; optional `with_script`, `hide_symbols`, `public`, `title`, `theme` (`paper` default, or `dark`) | the plain list of what a share link would publish, its `digest`, `data_json` (a file with the exact data) and `card_png` (the link preview picture); uploads nothing. Show the list to the user and ask |
| `share_upload` | `digest` from `share_preview` | only when the server was started with `--enable-sharing`: publishes exactly that page after the user's yes; `url`, `id`, a Markdown badge line and the delete command |
| `share_delete` | `id` | deletes a page this computer shared |

With `--python-dir PATH` (off by default) the server also offers `write_column_module` (`name`, `source`: writes
`PATH/agent_columns/<name>.py`, loads it, returns its column functions like `list_columns`) and
`delete_column_module` (`name`), at `write_safe` or above. The server trusts those files in its own process only;
runs that name them stay in this process even when Desk runs. It is trusted local code with the user's rights, not a
sandbox: see [the agent guide](../agent/AGENTS.md#python-columns-written-by-the-agent---python-dir-off-by-default).

Script tools reuse the `AgentSessionConfig.data_roots` / data catalogue roots.
Only `.rts` paths are accepted; traversal and symlinks outside those roots are
refused. Scripts, data files, output folders, bindings and the files a script names
(Includes, prices, exports) must all be inside the roots. Pass repeatable `--data-root /path/to/scripts` arguments to `photontest-mcp`,
or pass `data_roots=(...)` when constructing its Python server. Without an
override, the defaults are `./data`, `~/data` and `~/PhotonTest`. `write_script` requires `write_safe` or `destructive`
permissions; inspection tools also work in `read_only`. Existing cp1252 files
retain their encoding; characters outside cp1252 are refused before writing. New
files get normal file permissions. Paths inside the roots are shown in full in
error messages.

For example, call `write_script` with an allowed path and RTS source, then call
`check_script` on the same path. Fix any diagnostics and submit:

```json
{"path":"/configured/scripts/example.rts","mode":"test","wait":true,"wait_s":600}
```

`engine_options: {"core": "rust" | "python"}` picks the backtest core. `rust` is the
default for tests, sweeps and optimisations; `python` is the reference engine and is
used for scans and step sessions. Live trading steps on Rust by default
(`portfolio_options.core: python` keeps a deployment on Python). A script the Rust core cannot
run exactly falls back to `python` for the whole run. Run results carry
`core_path` (the core that ran) and `core_fallback` (`null`, or
`{"requested": "rust", "reason": "..."}`). See the
[engine options quick reference](../reference/ENGINE_OPTIONS_QUICK_REF.md).

`run_rts_script` defaults to returning immediately when Desk is running. With
`wait: true`, its `summary` includes status and metrics when done, or the current
status when the wait expires. `get_rts_run` defaults to `part: "status"` and
`wait_s: 0`; waits are bounded to 600 seconds. `part: "trades"` is paged with
`offset` and `limit` (default 50). `part: "equity"` is downsampled to `max_points`
(default 500). Scan/Optimize tables remain available in the stored
Desk run (`GET /api/rts/runs/{run_id}`); their ordinary metrics/trades may be empty.
Orders mode is unavailable through these agent tools.

A refused run returns `success: false`, `error` and `diagnostics` in the same shape
as `check_script` (line, column, code, message) and a `diagnostic.remedy`, so the agent can fix the line
and check again.

Every response is compact JSON, and responses in this loop stay under 50 KB by
default. `sweep_script` returns metrics per variant, paged with `offset` and
`limit` (default 50), and names the `best` variant (highest Sharpe unless `best_by`
names another metric; a tie keeps the earliest variant); each variant's trades and
equity are read through its `run_id`.

Both supported Desk launchers publish `$PHOTONDESK_DATA_DIR/runtime.json` with
mode 0600 and remove it at shutdown. It contains the backend URL, port, capability,
PID and configured Origin. Treat it as a credential; do not copy it into source
control or logs. MCP checks the PID and capability-protected health endpoint,
then calls `POST /api/rts/run` with the capability and Origin. The request accepts
`{path | source_text, mode, data, origin:"agent"}` and uses the existing
`RunManager.submit_run(rts=...)` path and shared run store. The response is a normal
Desk run including `id` and `session_id`; existing session/run GET routes work too.

When discovery or health fails, execution stays in-process. The call waits for the
run and returns `{run_id, status, metrics, testlist, n_trades, data_used, core_path,
core_fallback, warnings}`. `metrics` holds NetProfit, CAGR, MaxDD, Sharpe, MAR and Trades in the same units as sweep rows, `get_rts_run` and `compare_runs` (`get_metric_definitions` gives units; MaxDD is a positive percent). `testlist` is the RealTest results row as RealTest prints it (ROR and MaxDD as fractions). The run is saved in
the local result store, so `get_rts_run` and `compare_runs` work with its `run_id` (with
`--profile full`, so do `get_run_metrics`, `get_run_trades` and `get_run_equity_series`). In-process runs
are not copied into Desk. A submission failure after discovery returns an error
rather than risk executing the script twice.

Agent runs are stored with `source_kind: "agent"` and appear when opening Desk's
run browser. An already-open run browser currently refreshes only on completion
events from locally opened sessions; there is no global agent-run subscription.
The Playwright bridge spec records this remaining frontend integration gap.
