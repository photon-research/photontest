---
name: photontest-backtest
description: Backtest systematic trading strategies locally with PhotonTest, an open-source engine with a Rust core and an MCP server. Use when asked to write, check, run, compare or sweep a trading strategy backtest (RealTest-style .rts scripts), to import or check a RealTest script, or to check a backtest for look-ahead, missing costs or an overfit parameter choice.
license: MIT
compatibility: Needs the photontest package (Python 3.12 or newer for the Rust core). Linux x86-64, macOS and Windows 10/11 x64. Local market data in CSV or Parquet; the quick start downloads free daily ETF prices.
---

# Backtesting with PhotonTest

PhotonTest runs RealTest-style `.rts` strategy scripts on local data, with costs, on a Rust core. An agent drives
it through the MCP server (`photontest mcp`) or the command line. Docs: https://photonresearch.dev/photontest/docs
and https://photonresearch.dev/photontest/mcp. Source: https://github.com/photon-research/photontest.

## 1. Install and check

One-line installers (no admin rights; they bring Python 3.12, PhotonTest with PhotonDesk and the MCP server, and the
prebuilt Rust core). Set `PHOTONTEST_NO_DESK=1` first when there is no screen.

```bash
# macOS and Linux
curl -LsSf https://raw.githubusercontent.com/photon-research/photontest/main/install.sh | sh
```

```powershell
# Windows 10/11 (PowerShell)
powershell -ExecutionPolicy ByPass -c "irm https://raw.githubusercontent.com/photon-research/photontest/main/install.ps1 | iex"
```

Or, in a Python 3.12 or 3.13 virtual environment: `python -m pip install "photontest[data,mcp]" photon-rust-core`.

Before any research, and after every install or upgrade:

1. `photontest doctor` must exit 0. Fix every FAIL it prints (each has a `fix:` line). `--json` gives JSON.
2. `photontest reference check` must pass every case and exit 0.

If either fails, stop and report what it printed. Do not work around it.

First run: `photontest quickstart --json` (or the MCP tool `run_quickstart`) downloads free daily ETF prices (no key),
runs the Classic ETF Portfolio sample book on the Rust core and returns its numbers, the script path and a report.
When you report the numbers, say which size they are for: the script runs at
Leverage 1.5, the summary also has Leverage 1 (`other_leverage`), and `photontest quickstart --leverage 1` runs that size.

## 2. Start the MCP server

```bash
claude mcp add photontest -- photontest mcp --profile rts --data-root /abs/path/project
```

- `--profile rts` shows only the script tools; use it for `.rts` work. The default `full` profile adds
  PortfolioConfig, data and optimization tools.
- `--data-root PATH` is a folder the agent may use (repeat for more). Without it the roots are `./data` and
  `~/data`. Every script, data file, output folder and binding must be inside a data root; paths outside are refused.
- Other MCP clients run the same command. `photontest-mcp` is the same server.

## 3. The MCP loop

Tool names are exact.

0. `run_quickstart`: sample book and data in the first data root; returns `script` and `run_id` to continue from.
1. Data: `list_datasets` (paged with `limit`, `offset`), `describe_dataset` (symbols and date range),
   `default_data` (what a script without its own data runs on).
2. Write: `write_script(path, source_text)`. `read_script` and `list_scripts` read what is there.
   `language_guide(section)` returns the RTS language guide or one section, for example `Settings`.
3. Check: `check_script(path)` compiles without running and returns `diagnostics` with `line`, `col`, `code` and
   `message`. Fix every error before running.
4. Run: `run_rts_script(path, mode: "test", data: "<csv or parquet path in a root>",
   engine_options: {"core": "rust_only"})`. Returns `run_id`, `metrics`, `testlist`, `data_used`, `core_path`,
   `core_fallback`.
5. Read: `get_rts_run(run_id, part)` with `part` = `status`, `metrics`, `strategies`, `trades` (paged) or `equity`
   (downsampled with `max_points`). `get_metric_definitions` gives each metric's unit.
6. Change, check, run again, then `compare_runs(run_id_a, run_id_b)`.
7. Variants: `list_numbers(path)` names every number in the script (for example `data.slowavg@10:20`);
   `sweep_script(path, numbers, mode: "list" | "pct" | "random", values, engine_options: {"core": "rust_only"})`
   runs one variant per set and returns one row per variant with its own `run_id`. `alone_runs(path)` runs each
   strategy on its own and compares it with the full book.

A refused run returns `success: false` with `diagnostics` (line, col, message, remedy): fix that line, run
`check_script`, then run again. PhotonTest refuses what it cannot run faithfully; it does not guess.

Keep answers small: keep the `run_id`, read one part at a time, page trades, keep `max_points` low, and decide with
`metrics` and `compare_runs`.

## 4. The same steps on the command line

```bash
photontest -check strategy.rts --json                     # check without reading bars
photontest -test strategy.rts --data ./bars.parquet --output ./results --core rust_only --json
photontest -test strategy.rts --data ./bars.parquet --holdout-start 2023-01-01   # sealed holdout
photontest -optimize strategy.rts --data ./bars.parquet
photontest rt-audit strategy.rts                          # classify a RealTest script before import
```

`--bind SOURCE=LOCAL` maps a data path named in the script to a local file. `-test` writes `summary.csv`,
`trades.csv` and `equity.csv` to `--output`.

## 5. What the engine enforces

- Known look-ahead is refused: `DateBars`, and `FwdRet`, `FwdVol` or `Barrier` outside a `Learn` target. Future
  bar offsets are refused too. A decision never uses a value that was not known at that moment
  (`docs/RTS_LANGUAGE.md`, section 12).
- Nothing is dropped silently: unknown sections, settings and strategy items are refused, as are constructs it cannot
  reproduce (for example `KAMA`, `Random`, `WalkForward`). Each refusal names the item and the reason.
- Fills follow the script: a market entry defaults to `EntryTime: NextOpen` (the next bar's open); limit and stop
  orders work during the next bar. Costs come from `Commission` and `Slippage` (and related items) in the script.
- `core_path` says which core ran. Without `rust_only`, a script the Rust core cannot run falls back to the Python
  engine and `core_fallback` gives the reason; `rust_only` stops instead. Use `rust_only` for research.
- `--holdout-start DATE` ends the sample the bar before DATE; `--open-holdout REASON` with `--trial-log` records
  each opening.
- Orders mode writes an order file and never sends an order. It is not offered over MCP.

## 6. Recommended practice (not enforced)

State a hypothesis first. Keep a sealed holdout and open it once on frozen rules. Compare with a simple baseline
over the same dates. Include realistic costs and check that the edge survives 1.5x to 2x costs. Prefer a broad
parameter plateau over the single best `sweep_script` row (`best` is a diagnostic, not a pick). Watch trade count,
concentration and how many variants were tried. A backtest is research; it does not authorise live trading.
Say what was skipped when the user asks for a quick check.

## 7. Limits

- Supported: Linux x86-64, macOS (Apple Silicon and Intel), Windows 10/11 x64. Live trading (PhotonLive Pro, paid,
  not in this package) runs on a Linux server.
- The Rust core needs Python 3.12 or newer. On Python 3.10 or 3.11 only the slow Python engine runs and
  `photontest quickstart` does not work; do not do research there.
- Daily US equities and ETFs are the best-covered case. Futures, crypto and intraday have narrower data and
  execution coverage. Options, FX, bonds and multi-currency portfolios are unsupported or incomplete.
- Data is local CSV or Parquet that the user brings (or the quick start download). Its adjustments, membership,
  sessions and currency are the user's responsibility. Bundled demo data is synthetic.
- Not a drop-in RealTest replacement: it runs a documented subset, and a matching result does not prove parity with
  native RealTest.

## More

- Agent guide: `docs/agent/AGENTS.md`; recipes: `docs/agent/COOKBOOK.md`; language: `docs/RTS_LANGUAGE.md`
  (also the `language_guide` tool); limits: `docs/LIMITATIONS.md`; all docs for LLMs: `llms.txt`, `llms-full.txt`.
