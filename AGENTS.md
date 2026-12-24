# AGENTS.md (PhotonTest)

This file is for AI agents (Codex, Claude Code, Cursor and similar) that work in a PhotonTest source
checkout. Follow these rules literally. They protect the user's computer and make sure your results
match the results of the person who shared the strategy with you.

PhotonTest is a backtesting engine for systematic trading research. It runs RealTest-style `.rts`
scripts, a declarative strategy DSL and Python strategies, and has an MCP server for agents.

Maintainers: if `AGENTS.local.md` exists beside this file, read it too; it holds workspace-only rules.

## Start here

Do these two steps before any research, and again after every install or upgrade:

1. `photontest doctor` checks the install. It must exit 0. Fix every FAIL it prints (each has a
   `fix:` line) before you run anything else. `photontest doctor --json` gives the same report as JSON.
2. `photontest reference check` runs the shipped reference pack and compares the results with the
   expected ones. It must print PASS for every case and exit 0.

If either step fails, stop and tell the user what it printed. Do not work around it.

A first run for a new user: `photontest quickstart` downloads free daily ETF prices from Yahoo Finance (no key), runs
the Classic ETF Portfolio sample book on the Rust core and writes a report; `photontest quickstart --json` prints the
same summary as JSON. Through MCP the `run_quickstart` tool does the same inside the data root and returns a `run_id`.

## Install, including the Rust core

PhotonTest has two backtest cores. The Rust core is the fast one; use it for all research. The
Python engine is the slow reference. The Rust core needs Python 3.12 or newer. On Python 3.10 or
3.11 there is no Rust core: do not do research there.

Windows 10/11 (x64; ARM PCs run the x64 build), macOS (Apple Silicon and Intel) and Linux
x86-64, with Python 3.12, are the supported installs. To install for a user, run the one-line
installer for their system (it needs no admin rights and brings its own Python):

- Windows (PowerShell): `powershell -ExecutionPolicy ByPass -c "irm https://raw.githubusercontent.com/photon-research/photontest/main/install.ps1 | iex"`
- macOS and Linux: `curl -LsSf https://raw.githubusercontent.com/photon-research/photontest/main/install.sh | sh`

Set `PHOTONTEST_NO_DESK=1` first when you run without a screen. Success is `photontest doctor`
exiting 0 (the installer runs it). For a beta release folder, follow its `INSTALL.md`. The release
includes the compiled Rust core, so you only need Python. The backtest beta includes research tools only.

From a source checkout:

1. Install Rust with rustup: <https://rustup.rs>.
2. From the checkout root, make a virtual environment with Python 3.12 and install:

   ```bash
   python3.12 -m venv .venv
   source .venv/bin/activate          # Windows: .venv\Scripts\activate
   python -m pip install -U pip
   pip install -e ".[data,research]"
   pip install ./rust_core
   photontest doctor
   photontest reference check
   ```

   Add extras only when you need them: `gui` (PhotonDesk), `mcp` (MCP server), `plot` (charts).
   For example `pip install -e ".[data,research,gui,mcp]"`.
3. After every `git pull` that changes anything under `rust_core/`, run `pip install ./rust_core`
   again. `photontest doctor` says when the Rust core is missing or older than its source.

The Python engine may compile code on its first run. This can take several minutes and use a
lot of memory. Use `rust_only` to require the Rust core.

## Safe running

A careless agent can freeze the user's computer. Follow every rule here.

- Never run the whole test suite. Do not run `pytest`, `pytest tests` or `pytest -m ...` over the
  test folder. Leave the guard against a bare `pytest` in place. To check an install, use `photontest doctor` and
  `photontest reference check`.
- Run one backtest at a time. Run several at once only when `photontest doctor` recommends more
  than one worker, and never more than it recommends.
- Cap threads before long runs. Set `RAYON_NUM_THREADS` (Rust core) and `NUMBA_NUM_THREADS`
  (compiled Python parts) to the worker count `photontest doctor` recommends, or lower:

  ```bash
  export RAYON_NUM_THREADS=4 NUMBA_NUM_THREADS=4      # Windows PowerShell: $env:RAYON_NUM_THREADS=4
  ```

- Always set the worker count of an optimization or batch. Without `workers=`, `run_independent_batch`
  uses the `photontest doctor` ceiling. Pass `n_workers=` to `optimize`, and `--workers N` to `photontest-opt`.
  Pooled workers split the CPUs between their Rust thread pools.
- Large intraday datasets can use several gigabytes per run. Measure one run's peak memory before
  you run several.
  `photontest doctor` shows free memory and a worker ceiling (physical cores minus one, and at most
  one worker per 4 GB of free memory); for big panels use fewer.
- Never install into the system Python. Always use a virtual environment.
- Never start live trading or touch a PhotonLive Pro install unless the user asks for it in plain
  words.

## The Rust core rule

- Python API: always pass `options={"core": "rust_only"}`. Ordinary backtests via
  `pt.run_backtest` try the Rust core by default and fall back to
  Python with a `CoreFallbackWarning` if needed. `rust_only` stops if Rust cannot run the backtest.
- RTS scripts: always run `photontest -test SCRIPT --core rust_only --output results` (`-optimize`
  also takes `--core rust_only`). `-test` prints the result and writes `report.html`, `summary.csv`, `trades.csv`
  and `equity.csv`; `-optimize` prints the 10 best tests and writes `trials.csv`. If the script names a file on another computer, add `--bind 'SOURCE=LOCAL'`.
- MCP: pass `engine_options: {"core": "rust_only"}` to `run_rts_script` and `sweep_script`.
- Check `core_path == "rust"` on every result (`result["core_path"]` in Python, the `core:` line
  of the CLI, `core_path` in `--json` output and in MCP results).
- With `rust_only`, a script the Rust core cannot run stops with an error instead of quietly
  running on Python. When that happens, stop and report the reason to the user. Do not switch to
  `core="python"` or `core="rust"` to make it run, unless the user asks for that.
- Scans and step sessions use the Python engine by default; that is expected. A live deployment steps on Rust by
  default (`portfolio_options.core: python` keeps it on Python). `-orders` runs on Rust and says when it cannot.

## Where data and outputs go

`photontest doctor` lists the folders below and their free disk space.

- Your data: keep market data in its own folder, outside `photontest/` and `rust_core/`. Pass it
  with `--data PATH`, `--bind SOURCE=LOCAL`, or the `PHOTONTEST_DEFAULT_DATA` variable.
- Outputs: pass `--output DIR` to CLI runs. Write outputs to a folder made for them, never into
  the package folders.
- MCP: `--data-root` (default `./data` and `~/data`) limits every path of the MCP tools: their arguments, where
  exports go and the files a script names itself (Import CSVFile, DataValueFile, Include).
- PhotonDesk stores sessions and runs in `~/.local/share/photondesk` (`PHOTONDESK_DATA_DIR`
  changes it).
- The compile cache lives in `__pycache__` folders inside the installed package, or in
  `NUMBA_CACHE_DIR` if you set it.

## Cross-validate with the owner's results

The person who shares a strategy with you can share a reference pack beside it: a `.json` file with
the script and data hashes and the expected trades and results.

- After every install or upgrade: run `photontest doctor` and `photontest reference check`.
- Before you report strategy results: when a pack exists for that script, run it first:

  ```bash
  photontest reference check path/to/pack.json --bind SOURCE=LOCAL
  ```

  The check allows float noise and small differences, so a correct install on another machine
  passes. A real change fails and names the metric or strategy that moved.

  Exit codes: `0` no material difference; `1` a metric or strategy moved; `2` could not run (for example the Rust core
  is missing); `3` your data or script differs from the reference, so results are not comparable.
  `--json` prints the result as JSON.
- Only the pack's owner updates its accepted result, with
  `photontest reference compare PACK.json --bind SOURCE=LOCAL --accept "one-line reason"`.
- In every report of strategy results, include: the PhotonTest commit (`git rev-parse --short HEAD`,
  also shown by `photontest doctor`), the `core_path` of each run, and the sha256 of each data file
  (the pack output lists them; else `sha256sum FILE`, or `Get-FileHash FILE` on Windows).
- When results differ from the owner's, send the owner the full `reference check` output, the
  `photontest doctor` output and the commit. Never "fix" a difference by editing engine code
  (`photontest/`, `rust_core/`). `photontest support support.zip` makes a redacted support bundle
  you can attach; it never uploads anything.
- To make your own pack for someone else to check:
  `photontest reference make SCRIPT --out PACK.json [--bind SOURCE=LOCAL ...] [--data PATH] [--name NAME]`.
- Packs hash the script, bound files and files the script names directly; folders and nested includes
  are not hashed (`not hashed:` lines), so keep the pack beside the script with the same folder layout.

## Sharing results by link

`photontest share`, the MCP tools `share_preview` and `share_upload` (the latter only with `--enable-sharing`) and PhotonDesk's Share button publish a page on
photonresearch.dev. Never upload without the user's yes: first show the user exactly what goes out (`share_preview`'s
text with its `data_json` file, or `photontest share PATH --dry-run`), ask, and upload only after a clear yes in the
conversation. A block-list refusal stops the share: tell the user, and change nothing to get past it unless they say
so. Default to link-only (no `public`) and no script unless the user asks for them. `photontest share rerun ID` runs a
stranger's script: read it first.

## Choose a workflow

- Native Python: best when the user wants a runnable `.py` file or notebook.
- MCP: best when the user wants you to iterate through tools and report a summary.
- RTS scripts: write a `.rts` file and run it with `photontest -test SCRIPT --core rust_only --output results`, or
  through the MCP `--profile rts` tools.

If unclear, ask once: "Do you want a runnable Python file, or should I run this through MCP tools
and summarize?"

## Engine

Photon V3 is the only engine. Omit `engine` from engine options. Run it with
`pt.run_backtest`; `run_backtest_advanced_fast` is an older name of the same function. The Rust core and the
Python engine are two cores of Photon V3, built to give the same results. See
`docs/reference/ENGINE_ARCHITECTURE.md` and `docs/reference/ENGINE_OPTIONS_QUICK_REF.md`.

## Native Python API

```python
import photontest as pt
from photontest.examples.research_journey import demo_data

strategy = pt.AdvancedStrategy(name="Demo", side="long", entry_setup="C > MA(C, 3)",
                               exit_rule="bars_held >= 3", max_positions=1,
                               qty_type="percent", quantity=0.8)
result = pt.run_backtest(strategy, demo_data(), initial_capital=100_000,
                         options={"core": "rust_only"})
assert result["core_path"] == "rust"
print(pt.summary(result))
```

- High level: `AgentSession` (`photontest_agent.session`); `run_backtest_and_wait(...)` returns
  metrics. Pass `engine_options={"core": "rust_only"}`.
- Low level: `run_backtest(strategies, df_or_cache, ...)` from `photontest.engine.run` returns a raw
  dict; compute metrics with `pt.calculate_metrics(result)`.
- Recipes: `docs/agent/COOKBOOK.md`. Working examples: `examples/strategy_library/`.

The bundled demo data is synthetic. It says nothing about how a strategy would really do.

## Data contract

Backtests use a `(date, symbol)` MultiIndex DataFrame with `O, H, L, C, V` columns. Use the
offline demo, bring a CSV or Parquet file, or use free daily Yahoo Finance prices: `DataSource: Yahoo` in a script,
`--data yahoo:SPY,QQQ`, or `pt.load_yfinance_multiple(...)` in Python. The `data` extra adds Yahoo Finance and Parquet support.
For market data, check adjustments, membership, sessions and currency before running a strategy. Run
`photontest data check FILE --calendar NYSE` first: it says what looks wrong in the prices.

## MCP server

```bash
pip install -e ".[mcp]"
photontest-mcp --profile rts --data-root /abs/path/project      # .rts script tools
photontest-mcp --permissions write_safe                          # full tool set
```

Setup for each agent (`.mcp.json`, Codex `config.toml`), data roots and the RTS loop:
`docs/agent/AGENTS.md`. For PortfolioConfig runs use `validate_portfolio`, `probe_signals`,
`start_run`, `wait_for_run`, then the small result tools (`get_run_result_summary`,
`get_run_metrics`, paged `get_run_trades` and `get_run_equity_series`). Ask for small parts of a
result, not everything at once.

## PhotonDesk

PhotonDesk is the desktop app. Install the `gui` extra and run `photondesk`: the built
frontend ships with the source, so no Node.js is needed. After a frontend change, rebuild it
with `python -m scripts.build_photondesk_assets` (needs Node.js 20.19+ or 22.12+ and npm).
For frontend development, use `python -m scripts.photondesk_dev`. See the
[PhotonDesk guide](photondesk/README.md).

## Research discipline (recommended practices)

These are recommended defaults for serious strategy work, not hard blocks. Follow them by default, adapt when
the user asks for a quick exploratory check, and note what was skipped (full guide in
`docs/agent/AGENTS.md#research-discipline-recommended-practices`):

- **Hypothesis and baseline first:** state why an edge should exist, and compare against a simple benchmark (buy-and-hold, 60/40, or cash/T-bills) over the same dates.
- **IS/OOS plus sealed holdout:** keep a final holdout window untouched during development; open it once on frozen rules rather than re-tuning on it.
- **Cost and timing sensitivity:** include commissions, spread, slippage and borrow/funding, and check survival at 1.5x to 2x costs and conservative execution timing.
- **Simplicity and plateaus, not peaks:** keep rules simple, vary key parameters (+/-20% to +/-50%), and prefer wide stable plateaus over the single highest-Sharpe cell.
- **Sample size, trials, and hygiene:** report total variants tried, check trade count and outlier concentration, lag signals against lookahead, and check liquidity, survivorship and corporate-action data hygiene.
- **Before you report a strategy:** go through `docs/agent/REVIEW_CHECKLIST.md`, ten checks with the command for each.
- **Portfolio fit and paper gate:** judge sleeves inside the full portfolio, and treat a passing holdout as a case for paper trading before real capital.

## Live trading

A backtest is research. It does not authorize live trading or sending orders. Do not touch live
deployments unless the user asks in plain words. This repository has no live trading: that is
PhotonLive Pro, a separate paid product with its own license and a free trial. `photontest -orders`
writes an order sheet only; it never sends an order.

## For maintainers in a development checkout

Only if you change PhotonTest's own code:

- Between edits, run `python -m tools.test_lane quick`, or name the test files:
  `python -m pytest -q tests/test_x.py`. Run `python -m tools.test_lane changed` once, on the final
  version before landing.
- `python -m tools.test_lane full` runs the fast suite. It runs nightly and before a release, not before
  every merge. It takes a long time and uses several cores.
- `python -m tools.test_lane deep` is for releases.
- `TEST_WORKERS=N` sets the number of test workers. Never pass `-n auto`.
- Use synthetic data and neutral textbook strategies for new tests and examples. Keep private
  strategies and their data out of this repository.
- After you edit `docs/reference/DSL_REFERENCE.md`, `docs/reference/dsl/`, `docs/RTS_LANGUAGE.md` or
  `docs/agent/`, regenerate `llms.txt` and `llms-full.txt` with `python -m tools.generate_llms_txt`.
- A failing test marked `bookkeeping` means a generated file, copy, count or hand list is behind, not a
  behaviour fault. Run `python tools/refresh_generated.py` (about a minute): it rebuilds what it can, reruns
  `pytest -m bookkeeping`, and names any list a person must edit. No new full lane is needed for it.

## Key docs

- What PhotonTest does not do: `docs/LIMITATIONS.md`
- Install, compile cache, first backtest: `docs/guides/QUICK_START.md`
- Agent guide (MCP and the RTS loop): `docs/agent/AGENTS.md`; start page `docs/agent/README.md`
- Cookbook (native and MCP): `docs/agent/COOKBOOK.md`
- RTS language guide: `docs/RTS_LANGUAGE.md`; RealTest-style scripts in one page:
  `docs/PHOTONTEST_AND_REALTEST.md`
- DSL syntax: `docs/reference/DSL_REFERENCE.md`; where each field is legal:
  `docs/reference/dsl/DSL_FIELD_CONTEXT_MATRIX.md`
- Engine: `docs/reference/ENGINE_ARCHITECTURE.md`, `docs/reference/ENGINE_OPTIONS_QUICK_REF.md`
- Metrics: `docs/reference/METRICS_README.md`
- Examples: `examples/strategy_library/` (trailing stop:
  `examples/strategy_library/trend/breakout_trailing_stop.py`)
